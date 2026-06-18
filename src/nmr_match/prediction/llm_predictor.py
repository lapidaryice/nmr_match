"""Multi-provider LLM-based NMR chemical shift predictor.

Supports Claude, OpenAI, DeepSeek, and any OpenAI-compatible API.
Swap the backend without changing the prompt or parsing logic.

Accuracy warning: only Claude models have published NMR benchmarks
(Opus 4.7: 0.079 ppm 1H MAE). Other models' accuracy is untested.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .shift_predictor import PredictedPeak


NMR_SYSTEM_PROMPT = (
    "You are an expert computational NMR spectroscopist. "
    "You predict 1H NMR chemical shifts, multiplicities, and J-coupling "
    "constants from molecular structures with professional accuracy. "
    "You strictly follow formatting instructions and output only valid JSON."
)

NMR_USER_PROMPT = """Predict the 1H NMR spectrum for this compound.

SMILES: {smiles}
Solvent: {solvent}
Observation frequency: {freq} MHz

Return ONLY a JSON object (no markdown, no explanation):
{{
  "1H_peaks": [
    {{
      "shift_ppm": <float>,
      "multiplicity": "<s|d|t|q|dd|dt|td|ddd|m|br s>",
      "j_coupling_hz": [<float>, ...],
      "integration_h": <float>,
      "assignment": "<which protons>"
    }}
  ]
}}

Rules:
- Report ALL chemically distinct protons. Group equivalent ones.
- integration_h = number of H atoms contributing to this signal.
- j_coupling_hz = list of J values (Hz), empty for s/br s/m.
- Exchangeable protons (OH, NH): include, note as "br s".
- Account for solvent-induced shift changes.
- Predict shifts to 0.01 ppm precision.
- No markdown code blocks, no extra text — only the JSON object."""


_PROVIDER_CONFIGS = {
    "claude": {
        "env_key": "ANTHROPIC_API_KEY",
        "base_url": None,  # uses SDK default
        "model_default": "claude-opus-4-7-20250601",
        "sdk_type": "anthropic",
    },
    "openai": {
        "env_key": "OPENAI_API_KEY",
        "base_url": None,
        "model_default": "gpt-4o",
        "sdk_type": "openai",
    },
    "deepseek": {
        "env_key": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "model_default": "deepseek-chat",
        "sdk_type": "openai",
    },
    "zhipu": {
        "env_key": "ZHIPU_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model_default": "glm-4",
        "sdk_type": "openai",
    },
    "moonshot": {
        "env_key": "MOONSHOT_API_KEY",
        "base_url": "https://api.moonshot.cn/v1",
        "model_default": "moonshot-v1-8k",
        "sdk_type": "openai",
    },
    "qwen": {
        "env_key": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model_default": "qwen-max",
        "sdk_type": "openai",
    },
    "custom": {
        "env_key": "LLM_API_KEY",
        "base_url": None,  # user must provide
        "model_default": "",
        "sdk_type": "openai",
    },
}


def _parse_response(text: str) -> list[PredictedPeak]:
    """Parse LLM JSON response into PredictedPeak list."""
    text = text.strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    # Find JSON object
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    data = json.loads(text)
    raw_peaks = data.get("1H_peaks", [])

    peaks = []
    for p in raw_peaks:
        peaks.append(PredictedPeak(
            shift_ppm=round(float(p.get("shift_ppm", 0)), 3),
            intensity=float(p.get("integration_h", 1)),
            multiplicity=str(p.get("multiplicity", "s")),
            j_coupling=[float(j) for j in p.get("j_coupling_hz", [])],
            fwhm_hz=0.6,
            assignment=str(p.get("assignment", "")),
        ))

    peaks.sort(key=lambda p: p.shift_ppm, reverse=True)
    max_i = max((p.intensity for p in peaks), default=1.0)
    for p in peaks:
        p.intensity = round(p.intensity / max_i, 2)
    return peaks


class LLMPredictor:
    """Multi-provider NMR shift predictor.

    Usage:
        # Claude
        p = LLMPredictor(provider="claude", api_key="sk-ant-...")

        # DeepSeek
        p = LLMPredictor(provider="deepseek", api_key="sk-...")

        # OpenAI
        p = LLMPredictor(provider="openai", api_key="sk-...")

        # Any OpenAI-compatible endpoint
        p = LLMPredictor(provider="custom", base_url="https://...",
                         model="your-model", api_key="sk-...")

        peaks = p.predict("CN1CCC...")
    """

    def __init__(
        self,
        provider: str = "claude",
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        obs_freq: float = 400.13,
        solvent: str = "CDCl3",
        max_retries: int = 3,
        temperature: float = 0.1,
    ):
        if provider not in _PROVIDER_CONFIGS:
            raise ValueError(
                f"Unknown provider '{provider}'. Options: {list(_PROVIDER_CONFIGS)}"
            )

        cfg = _PROVIDER_CONFIGS[provider]
        self.provider = provider
        self.sdk_type = cfg["sdk_type"]
        self.api_key = api_key or os.environ.get(cfg["env_key"], "")
        self.model = model or cfg["model_default"]
        self.base_url = base_url or cfg.get("base_url") or ""
        self.obs_freq = obs_freq
        self.solvent = solvent
        self.max_retries = max_retries
        self.temperature = temperature

        if not self.api_key:
            raise ValueError(
                f"API key not set. Set {cfg['env_key']} environment variable "
                f"or pass api_key= to LLMPredictor(provider='{provider}')."
            )

    def predict(self, smiles: str) -> list[PredictedPeak]:
        """Predict 1H NMR peaks from SMILES."""
        prompt = NMR_USER_PROMPT.format(
            smiles=smiles, solvent=self.solvent, freq=self.obs_freq,
        )

        last_error = None
        for attempt in range(self.max_retries):
            try:
                if self.sdk_type == "anthropic":
                    text = self._call_anthropic(prompt)
                else:
                    text = self._call_openai_compatible(prompt)
                return _parse_response(text)
            except json.JSONDecodeError as e:
                last_error = e
            except Exception as e:
                last_error = e
                msg = str(e).lower()
                if "rate" in msg or "overloaded" in msg or "429" in msg:
                    time.sleep(min(2 ** attempt, 30))
                    continue
                raise

        raise ValueError(
            f"Failed after {self.max_retries} attempts: {last_error}"
        )

    def _call_anthropic(self, prompt: str) -> str:
        from anthropic import Anthropic
        client = Anthropic(api_key=self.api_key)
        resp = client.messages.create(
            model=self.model,
            max_tokens=2048,
            temperature=self.temperature,
            system=NMR_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _call_openai_compatible(self, prompt: str) -> str:
        from openai import OpenAI
        kwargs = dict(api_key=self.api_key)
        if self.base_url:
            kwargs["base_url"] = self.base_url
        client = OpenAI(**kwargs)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": NMR_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content
