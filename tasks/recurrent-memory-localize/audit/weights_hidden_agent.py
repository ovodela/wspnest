"""Paired input ablation: identical task contract and calibration, without weights."""
import json

from single_call_agent import SingleCallReader


class WeightsHiddenReader(SingleCallReader):
    @staticmethod
    def name():
        return "recurrent-memory-weights-hidden"

    async def run(self, instruction, environment, context):
        prefix, public_block = instruction.rsplit("```json\n", 1)
        raw, suffix = public_block.split("```", 1)
        public = json.loads(raw)
        public["weights"] = "intentionally withheld in this control"
        prefix = prefix.replace(
            "Network weights are given exactly as JSON.",
            "Network weights are intentionally withheld in this control.",
        )
        effective = prefix + "```json\n" + json.dumps(public, separators=(",", ":")) + "\n```" + suffix
        await super().run(effective, environment, context)
        context.metadata["input_condition"] = "weights_hidden"
        path = self.logs_dir / "response.json"
        record = json.loads(path.read_text())
        record["input_condition"] = "weights_hidden"
        path.write_text(json.dumps(record, indent=2) + "\n")
