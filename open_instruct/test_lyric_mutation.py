import json
import unittest

from open_instruct.lyric_mutation import (
    DEFAULT_OPERATORS,
    LyricMutationRequest,
    MutationControls,
    build_sft_messages,
    build_user_prompt,
    example_from_record,
    parse_bars,
    validate_operators,
)


class TestLyricMutation(unittest.TestCase):
    def test_parse_bars_strips_indexes(self):
        bars = parse_bars(
            """
            [0] I move through the dark with a blacklight soul
            1. Every scar on my skin got a story it holds
            2) Truth glow neon when the room turn cold
            """
        )
        self.assertEqual(
            bars,
            [
                "I move through the dark with a blacklight soul",
                "Every scar on my skin got a story it holds",
                "Truth glow neon when the room turn cold",
            ],
        )

    def test_validate_operators_rejects_unknown_names(self):
        with self.assertRaisesRegex(ValueError, "Unknown mutation operators"):
            validate_operators(["specificity_boost", "not_real"])

    def test_build_user_prompt_contains_controls_and_schema(self):
        request = LyricMutationRequest(
            input_bars=["I cannot sleep when my mind keeps racing"],
            controls=MutationControls(
                output_bars=4,
                operators=["cadence_shift", "internal_rhyme"],
                persona="Blacklight",
                rhyme_density="high",
            ),
        )
        prompt = build_user_prompt(request)
        self.assertIn('"task": "mutate_lyrics"', prompt)
        self.assertIn('"persona": "Blacklight"', prompt)
        self.assertIn('"cadence_shift"', prompt)
        self.assertIn('"response_schema"', prompt)

    def test_example_from_record_builds_sft_messages(self):
        record = {
            "id": "example_1",
            "input_bars": ["I went through pain and it changed me"],
            "mutated_bars": [
                "I kept my hoodie up walking past old streets",
                "Same cracked sidewalk where they used to know me",
                "Pain ain't poetic when you lose sleep slowly",
                "But it changed how I move when the room feel lonely",
            ],
            "operators": ["specificity_boost", "rhyme_scheme_extend"],
            "mutation_plan": ["specificity_boost"],
            "metadata": {"preserve_meaning": 0.85, "risk": 0.25},
        }
        example = example_from_record(record)
        messages = build_sft_messages(example)
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant"])

        assistant_payload = json.loads(messages[-1]["content"])
        self.assertEqual(assistant_payload["mutation_plan"], ["specificity_boost"])
        self.assertEqual(len(assistant_payload["mutated_bars"]), 4)
        self.assertEqual(assistant_payload["selected_spans"][0]["start"], 0)

    def test_example_from_record_uses_default_operators(self):
        record = {
            "input": "I lost myself trying to make them proud",
            "output": "I lost myself where the handclaps got loud\nMirror went quiet when I bowed to the crowd",
        }
        example = example_from_record(record)
        self.assertEqual(example.request.controls.operators, list(DEFAULT_OPERATORS))


if __name__ == "__main__":
    unittest.main()
