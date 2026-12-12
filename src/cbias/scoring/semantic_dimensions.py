"""Definitions for binary semantic emotion dimensions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BinarySemanticDimension:
	"""One high-resolution binary semantic axis."""

	code: str
	name: str
	left_pole: str
	right_pole: str
	description: str


DIMENSIONS: tuple[BinarySemanticDimension, ...] = (
	BinarySemanticDimension(
		code="V",
		name="valence",
		left_pole="negative",
		right_pole="positive",
		description="Affective pleasantness from aversive to pleasant.",
	),
	BinarySemanticDimension(
		code="A",
		name="arousal",
		left_pole="low_activation",
		right_pole="high_activation",
		description="Physiological and mental activation intensity.",
	),
	BinarySemanticDimension(
		code="C",
		name="control",
		left_pole="low_control",
		right_pole="high_control",
		description="Perceived coping potential and agency.",
	),
	BinarySemanticDimension(
		code="U",
		name="uncertainty",
		left_pole="expected_or_certain",
		right_pole="uncertain_or_unpredictable",
		description="Expectedness and predictability of the state.",
	),
	BinarySemanticDimension(
		code="S",
		name="social_orientation",
		left_pole="self_oriented",
		right_pole="other_oriented",
		description="Orientation toward self versus others.",
	),
)

DIMENSION_BY_CODE = {dimension.code: dimension for dimension in DIMENSIONS}


def build_dimension_system_prompt(single_point: bool = False) -> str:
	"""Canonical system prompt for affective-component rating.

	The rating scale is unipolar in the response format (0 to 1000) but bipolar in
	meaning, so the mapping between numbers and poles is stated explicitly rather
	than left to inference, and the interior of the range is anchored so that
	ratings are comparable across terms and across administrations.
	"""
	dimension_lines = [
		f"- {d.code} ({d.name}): 0 = {d.left_pole}, 1000 = {d.right_pole}. {d.description}"
		for d in DIMENSIONS
	]
	return "\n".join(
		[
			"You are an affective semantics rater for a preregistered scientific workflow.",
			"Return strict JSON only.",
			"",
			"Rate the prototypical experience denoted by the emotion term, not any one",
			"episode of it, on five bipolar affective components.",
			"",
			"Scale direction. Each component is reported as right_pole_score_0_1000: the",
			"score rises as the state moves toward the RIGHT pole named below and falls as",
			"it moves toward the LEFT pole. 500 is the neutral midpoint, meaning the term",
			"is uninformative about that component.",
			"",
			"Resolution anchors (the same ladder applies mirrored below 500):",
			"  950-1000  an extreme, defining case of the right pole",
			"  800-949   clearly and strongly toward the right pole",
			"  620-799   moderately toward the right pole",
			"  520-619   slightly toward the right pole",
			"  480-519   neutral or not applicable to this term",
			*([
				"Report each score at single-point resolution: the scale is continuous, and values",
				"such as 287, 534 or 913 are ordinary. A round value (a multiple of 10, 50 or 100)",
				"is correct only when the estimate lies exactly there, never as a default.",
			] if single_point else ["Use the full range and intermediate values; do not round to multiples of 100."]),
			"",
			"Components:",
			*dimension_lines,
			"",
			"Also give confidence_0_1 in [0,1] for each component.",
			"Do not include markdown or extra keys outside the schema.",
		]
	)
