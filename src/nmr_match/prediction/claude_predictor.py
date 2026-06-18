"""Claude API-based NMR chemical shift predictor.

Uses Claude Opus 4.7 to predict 1H and 13C NMR spectra from SMILES
structures. Based on Anthropic's June 2026 benchmark showing Claude
Opus 4.7 achieves 0.079 ppm 1H MAE vs ChemDraw/MestReNova.

Requires: ANTHROPIC_API_KEY environment variable or api_key parameter.
"""

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .shift_predictor import PredictedPeak


@dataclass
class PredictionResult:
    peaks_1h: list[PredictedPeak] = field(default_factory=list)
    peaks_13c: list[dict] = field(default_factory=list)
    solvent_used: str = "CDCl3"
    model_used: str = ""
    raw_response: str = ""


NMR_PREDICTION_PROMPT = """You are an expert NMR spectroscopist. Predict the 1H NMR spectrum for the compound below.

SMILES: {smiles}
Solvent: {solvent}
Observation frequency: {freq} MHz

Return a JSON object with this exact structure:
{{
  "1H_peaks": [
    {{
      "shift_ppm": <float>,
      "multiplicity": "<s|d|t|q|dd|dt|td|ddd|m|br s|br d>",
      "j_coupling_hz": [<float>, ...],
      "integration_h": <float>,
      "assignment": "<brief description of which protons>"
    }}
  ],
  "notes": "<any caveats about the prediction>"
}

Rules:
- Report ALL chemically distinct protons. Group equivalent protons into one peak.
- integration_h is the number of equivalent protons for that signal.
- j_coupling_hz is a list of J-values for the multiplicity (empty list for s, br s, m).
- Multiplicity uses first-order splitting: s, d, t, q, dd, dt, td, ddd, m.
- Exchangeable protons (OH, NH) should be included but noted as broad (br s).
- Shifts must account for the specified solvent.
- Predict shifts to 0.01 ppm precision.
- Do NOT omit any proton environments.

Return ONLY the JSON, no markdown code blocks, no explanatory text."""


def _build_system_prompt() -> str:
    return (
        "You are an expert computational NMR spectroscopist. "
        "You predict 1H NMR chemical shifts, multiplicities, and J-coupling "
        "constants from molecular structures with professional accuracy. "
        "You strictly follow formatting instructions and output only valid JSON."
    )


def parse_claude_response(text: str) -> list[PredictedPeak]:
    """Parse Claude's JSON response into PredictedPeak objects."""
    # Strip any markdown code blocks
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    # Try to find JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)

    data = json.loads(text)
    peaks_1h = data.get("1H_peaks", [])

    results = []
    for p in peaks_1h:
        shift = float(p.get("shift_ppm", 0))
        integration = float(p.get("integration_h", 1))
        multiplicity = str(p.get("multiplicity", "s"))
        j_coupling = [float(j) for j in p.get("j_coupling_hz", [])]
        assignment = str(p.get("assignment", ""))

        results.append(PredictedPeak(
            shift_ppm=round(shift, 3),
            intensity=integration,
            multiplicity=multiplicity,
            j_coupling=j_coupling,
            fwhm_hz=0.6,
            assignment=assignment,
        ))

    # Sort by shift descending (NMR convention)
    results.sort(key=lambda p: p.shift_ppm, reverse=True)

    # Normalize intensities
    max_int = max(p.intensity for p in results) if results else 1.0
    for p in results:
        p.intensity = round(p.intensity / max_int, 2)

    return results


class ClaudePredictor:
    """Claude API-based NMR shift predictor.

    Uses Anthropic's Claude Opus 4.7 model which achieves state-of-the-art
    NMR prediction accuracy (0.079 ppm 1H MAE, per June 2026 benchmark).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-opus-4-7-20250601",
        obs_freq: float = 400.13,
        solvent: str = "CDCl3",
        max_retries: int = 2,
    ):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = model
        self.obs_freq = obs_freq
        self.solvent = solvent
        self.max_retries = max_retries

    def predict(self, smiles: str) -> list[PredictedPeak]:
        """Predict 1H NMR peaks from SMILES using Claude API."""
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. Set the environment variable "
                "or pass api_key to ClaudePredictor()."
            )

        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key)

        prompt = NMR_PREDICTION_PROMPT.format(
            smiles=smiles,
            solvent=self.solvent,
            freq=self.obs_freq,
        )

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.messages.create(
                    model=self.model,
                    max_tokens=2048,
                    temperature=0.1,  # Low temp for reproducibility
                    system=_build_system_prompt(),
                    messages=[{"role": "user", "content": prompt}],
                )

                text = response.content[0].text
                return parse_claude_response(text)

            except json.JSONDecodeError as e:
                last_error = e
                if attempt < self.max_retries:
                    continue
            except Exception as e:
                last_error = e
                if "rate" in str(e).lower() or "overloaded" in str(e).lower():
                    import time
                    time.sleep(2 ** attempt)
                    continue
                raise

        raise ValueError(f"Failed to parse Claude response after {self.max_retries + 1} attempts: {last_error}")
