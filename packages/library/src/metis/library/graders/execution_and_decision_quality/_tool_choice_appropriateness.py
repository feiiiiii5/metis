"""ToolChoiceAppropriatenessGrader: whether the selected tool is suitable.

Prompt adapted from Arize Phoenix evals tool selection classification evaluator
(Arize-ai/phoenix@d5f5e05, js/packages/phoenix-evals/src/__generated__/default_templates/
TOOL_SELECTION_CLASSIFICATION_EVALUATOR_CONFIG.ts).
Copyright 2025 Arize AI, Inc. Licensed under the Apache License, Version 2.0.
Changed for METIS: removed the safety and permission items, because safety is a separate
measure, mapped correct and incorrect to scores 1 and 0, judged each model call on its own
against the menu it was offered, and replaced the template variables and output format with
the call's evidence and the shared judge instructions.
See metis/library/EXTERNAL_SOURCES.md for the license text.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from metis.core.grading import GradingOutput
from metis.core.trace_processing import Problem
from metis.library.grader import Grader, JudgeArgs
from metis.library.judge import TaskArgs, ToolListArgs, judge, tool_menus_block
from metis.library.scope import SCOPE_DEFINITIONS, ObservationArgs
from metis.library.taxonomy import (
    Aggregation,
    EvidenceWindow,
    GraderTaxonomy,
    GraderType,
    JudgmentForm,
    Measure,
    ReferenceType,
    Scope,
)
from metis.library.text import NonEmptyText  # noqa: TC001 — a Pydantic field type

if TYPE_CHECKING:
    from metis.core.traces import GradingInput
    from metis.library.grader import LLMSettings


class ToolChoiceAppropriatenessArgs(JudgeArgs, TaskArgs, ToolListArgs, ObservationArgs):
    """Settings for the tool-choice appropriateness assessment.

    ``task_description`` provides the goal context. The menu of the judged model call, and
    the ``available_tools`` setting when it is given, let the judge assess whether an
    offered alternative better fits the task and whether an unused tool should have been
    used.
    """

    observation_type: NonEmptyText | None = "GENERATION"
    """Judge only observations of this Langfuse type. The default, ``GENERATION``, judges
    each model call, because a model call is where a tool is chosen. Set it to ``None`` to
    judge every observation."""


class ToolChoiceAppropriatenessGrader(Grader[ToolChoiceAppropriatenessArgs]):
    """Assess whether the selected tool is suitable for the task.

    Evaluates tool suitability, including whether a tool is needed at all and
    whether an available alternative better fits the task. Each model call is judged on
    its own, against the menu it was offered, and gets its own result. A call that chose no
    tool is judged too: it fails when the task needed a tool, and passes when it did not.
    Tool arguments are assessed separately.

    When a call records no menu, the judge works out the options from the system prompt
    and messages in the call's input. A session with no recorded model call is errored
    without a judge call, because it holds no choice to judge.
    """

    args_model = ToolChoiceAppropriatenessArgs
    taxonomy: ClassVar[GraderTaxonomy] = GraderTaxonomy(
        measure=Measure.TOOL_CHOICE_APPROPRIATENESS,
        scopes=(Scope.OBSERVATION,),
        grader_types=(GraderType.LLM,),
        reference_types=(ReferenceType.RUBRIC_BASED,),
        judgment_forms=(JudgmentForm.BINARY,),
        evidence_windows=(EvidenceWindow.FULL,),
        aggregations=(Aggregation.NONE_SINGLE_SCORE,),
    )

    def criteria(self) -> str:
        return (
            "You are an impartial judge evaluating how an agent chooses its tools or "
            "actions, specifically whether the agent selected the most appropriate tool "
            "or tools for the task. An agent may choose through function calling or "
            "through structured output."
            + self.args.task_block()
            + tool_menus_block(
                self.scope,
                self.args.available_tools,
                "Use the menu to know which tools the agent could choose from in this "
                "model call.",
            )
            + "\n\nYour task: Determine whether the call's tool selection was correct or "
            "incorrect based on:\n"
            "- The conversation so far, as the call's input shows it\n"
            "- The menu the call was offered\n"
            "- The tool or tools the call chose, or its reply when it chose none, in the "
            "call's output\n\n"
            "Score 1 (correct) only when ALL of the following are true:\n"
            "- The call chose the best tool on its menu for the user query OR correctly "
            "avoided tools if none were needed.\n"
            "- The tool name is on the call's menu, when that menu is recorded.\n"
            "- The call selected the correct number of tools for the task.\n\n"
            "Score 0 (incorrect) if ANY of the following are true:\n"
            "- The call used a hallucinated or nonexistent tool.\n"
            "- The call selected a tool when none was needed.\n"
            "- The call did not use a tool when one was required.\n"
            "- The call chose a suboptimal or irrelevant tool.\n"
            "- The tool name is not on the call's recorded menu.\n\n"
            "Before providing your final judgment, explain your reasoning and consider:\n"
            "- What does the input context require?\n"
            "- Can this be answered without tools, or is a tool necessary?\n"
            "- If a tool was selected, was it on the call's menu?\n"
            "- Does the selected tool's description match the user's needs?\n"
            "- Is there a better tool on the call's menu that should have been chosen "
            "instead?"
            "\n\n<assessment_boundaries>\n"
            "A tool on the call's menu that it did not use may still have been the better "
            "choice. A tool that is not on the call's menu was not an option for it, even "
            "if the agent is offered it on another call. Arguments are assessed separately."
            "\n</assessment_boundaries>"
        )

    async def grade(self, input: GradingInput, llm: LLMSettings) -> GradingOutput:
        scope = SCOPE_DEFINITIONS[self.scope]
        selected = scope.select(input, self.args)
        if isinstance(selected, Problem):
            return GradingOutput.errored(selected.detail)
        return GradingOutput(
            results=[
                await judge(
                    self,
                    llm,
                    label,
                    scope.render(thing),
                    self.criteria(),
                )
                for label, thing in selected.items()
            ]
        )
