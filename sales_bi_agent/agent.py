
import json

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from analysis import (
    get_dataset_profile,
    analyze_column as perform_column_analysis,
    group_analysis as perform_group_analysis,
    filter_analysis as perform_filter_analysis,
    get_numeric_summary,
    get_dataset_preview,
    get_data_quality
)


# ==========================================
# MAIN AI AGENT
# ==========================================

def ask_agent(question, df):

    if df is None or df.empty:
        return "Please upload a valid dataset before asking questions."

    if not question or not question.strip():
        return "Please enter a question."

    data = df.copy()

    # ==========================================
    # TOOL 1: DATASET INFORMATION
    # ==========================================

    @tool
    def get_dataset_info() -> str:
        """Get the dataset profile including rows, columns,
        data types, numeric columns, text columns,
        date columns and missing values."""

        result = get_dataset_profile(data)

        return json.dumps(result, default=str, indent=2)

    # ==========================================
    # TOOL 2: COLUMN ANALYSIS
    # ==========================================

    @tool
    def analyze_column(column: str, operation: str) -> str:
        """Perform calculations on any dataset column.

        Supported operations:
        sum, mean, median, min, max,
        count, unique_count, unique_values.

        Use the exact column name from the dataset.
        """

        result = perform_column_analysis(
            data,
            column,
            operation
        )

        return json.dumps(result, default=str)

    # ==========================================
    # TOOL 3: GROUP ANALYSIS
    # ==========================================

    @tool
    def group_analysis(
        group_by: str,
        metric: str,
        operation: str
    ) -> str:
        """Group dataset records by one column
        and calculate a metric for each group.

        Supported operations:
        sum, mean, count, unique_count.

        Example:
        group_by='Department'
        metric='Salary'
        operation='mean'
        """

        result = perform_group_analysis(
            data,
            group_by,
            metric,
            operation
        )

        return json.dumps(result, default=str)

    # ==========================================
    # TOOL 4: FILTER ANALYSIS
    # ==========================================

    @tool
    def filter_analysis(
        column: str,
        value: str,
        metric: str,
        operation: str
    ) -> str:
        """Filter records using an exact column value
        and calculate a result on another column.

        Supported operations:
        sum, mean, median, min, max,
        count, unique_count, unique_values.
        """

        result = perform_filter_analysis(
            data,
            column,
            value,
            metric,
            operation
        )

        return json.dumps(result, default=str)

    # ==========================================
    # TOOL 5: NUMERIC SUMMARY
    # ==========================================

    @tool
    def numeric_summary() -> str:
        """Get statistical information for all numeric
        columns, including count, mean, standard deviation,
        minimum, maximum and quartiles."""

        result = get_numeric_summary(data)

        return json.dumps(result, default=str)

    # ==========================================
    # TOOL 6: DATASET PREVIEW
    # ==========================================

    @tool
    def dataset_preview() -> str:
        """Get the first five rows of the uploaded dataset."""

        result = get_dataset_preview(data)

        return result.to_json(
            orient="records",
            date_format="iso"
        )

    # ==========================================
    # TOOL 7: DATA QUALITY
    # ==========================================

    @tool
    def data_quality() -> str:
        """Check total missing values, duplicate rows,
        total cells and complete rows in the dataset."""

        result = get_data_quality(data)

        return json.dumps(result, default=str)

    # ==========================================
    # REGISTER ALL TOOLS
    # ==========================================

    tools = [
        get_dataset_info,
        analyze_column,
        group_analysis,
        filter_analysis,
        numeric_summary,
        dataset_preview,
        data_quality
    ]

    # ==========================================
    # INITIALIZE LLM
    # ==========================================

    try:

        llm = ChatOllama(
            model="llama3.2",
            temperature=0
        )

        ai = llm.bind_tools(tools)

        # ==========================================
        # SYSTEM INSTRUCTIONS
        # ==========================================

        system_prompt = """
        You are a Universal AI Data Analyst Agent.

        Your job is to analyze different types of
        uploaded tabular datasets.

        The dataset may contain information about:
        sales, employees, students, customers,
        finance, products, education or other topics.

        IMPORTANT RULES:

        1. Always understand the user's question first.

        2. Use the available Python tools to obtain
           actual dataset information and calculations.

        3. Never invent values, statistics or results.

        4. Never assume fixed column names.

        5. Use the exact column names available
           in the uploaded dataset.

        6. For numerical questions, use the appropriate
           analysis tool instead of guessing.

        7. For comparison questions, use group_analysis.

        8. For filtered questions, use filter_analysis.

        9. For general dataset questions, use
           get_dataset_info or numeric_summary.

        10. If the requested information does not
            exist in the dataset, clearly explain that.

        11. Do not claim that a calculation was performed
            unless a tool returned its result.

        12. Explain the final answer in simple English.

        13. Do not assume that every numeric column
            represents money, salary or revenue.

        14. If the question is ambiguous, ask the user
            to clarify the required column or calculation.
        """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question)
        ]

        # ==========================================
        # TOOL CALLING LOOP
        # ==========================================

        for _ in range(8):

            response = ai.invoke(messages)

            messages.append(response)

            if not response.tool_calls:
                return response.content

            for call in response.tool_calls:

                selected_tool = next(
                    (
                        item for item in tools
                        if item.name == call["name"]
                    ),
                    None
                )

                if selected_tool is None:

                    result = "Requested tool was not found."

                else:

                    try:
                        result = selected_tool.invoke(
                            call["args"]
                        )

                    except Exception as error:
                        result = (
                            "Analysis error: "
                            + str(error)
                        )

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=call["id"]
                    )
                )

        return (
            "The analysis required too many steps. "
            "Please ask a more specific question."
        )

    except Exception as error:

        return (
            "Unable to process your question. "
            "Please check whether Ollama is running "
            "and the llama3.2 model is available. "
            f"Error: {error}"
        )
