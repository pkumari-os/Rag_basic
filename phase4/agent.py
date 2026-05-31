import os
import sys
import json

# Make sure Python can find the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from google import genai
from google.genai.types import (
    GenerateContentConfig,
    Tool,
    FunctionDeclaration,
    Part,
)
from phase1.retriever import search_ifc_report
from phase1.embedder import get_genai_client

class FinancialAgent:
    """
    Phase 4 Agent: Implements a basic ReAct loop for multi-step financial reasoning.
    """
    
    def __init__(self, model_id="gemini-2.0-flash"):
        self.client = get_genai_client()
        self.model_id = model_id

    def run(self, user_query: str):
        system_instruction = "You are a financial analyst at IFC. Use search_ifc_report to solve multi-step queries."
        chat = self.client.chats.create(
            model=self.model_id,
            config=GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[Tool(function_declarations=[
                    FunctionDeclaration(
                        name="search_ifc_report",
                        description="Search the IFC Annual Report 2024.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "query": {"type": "STRING", "description": "The search query."}
                            },
                            "required": ["query"]
                        }
                    )
                ])],
            )
        )

        response = chat.send_message(user_query)
        for _ in range(5):
            calls = [p.function_call for p in response.candidates[0].content.parts if p.function_call]
            if not calls:
                yield {"type": "answer", "content": response.text}
                return
            
            responses = []
            for call in calls:
                yield {"type": "thought", "content": f"Reasoning and searching: {call.args['query']}"}
                obs = search_ifc_report(call.args["query"])
                yield {"type": "observation", "content": obs}
                responses.append(Part.from_function_response(name=call.name, response={"result": obs}))
            response = chat.send_message(responses)
