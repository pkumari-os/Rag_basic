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

class SelfRAGAgent:
    """
    Phase 5 Agent: Implements Self-RAG with Relevance and Hallucination grading.
    """
    
    def __init__(self, model_id="gemini-2.0-flash"):
        self.client = get_genai_client()
        self.model_id = model_id

    def _safe_parse_json(self, text: str) -> dict:
        try:
            clean_text = text.strip()
            if clean_text.startswith("```"):
                parts = clean_text.split("```")
                if len(parts) >= 3:
                    clean_text = parts[1]
                    if clean_text.startswith("json"):
                        clean_text = clean_text[4:]
            data = json.loads(clean_text)
            return data[0] if isinstance(data, list) else data
        except:
            return {}

    def _grade_relevance(self, query: str, context: str) -> bool:
        prompt = f"Query: {query}\nContext: {context}\nGrade if the context is relevant. Return JSON: {{\"relevant\": true/false}}"
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=GenerateContentConfig(response_mime_type="application/json")
        )
        return self._safe_parse_json(response.text).get("relevant", True)

    def _check_hallucination(self, answer: str, context: str) -> bool:
        prompt = f"Context: {context}\nAnswer: {answer}\nIs this a hallucination? Return JSON: {{\"hallucination\": true/false}}"
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=GenerateContentConfig(response_mime_type="application/json")
        )
        return not self._safe_parse_json(response.text).get("hallucination", False)

    def run(self, user_query: str):
        system_instruction = "You are a financial analyst. Use search_ifc_report to answer. Verify your work."
        chat = self.client.chats.create(
            model=self.model_id,
            config=GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[Tool(function_declarations=[
                    FunctionDeclaration(
                        name="search_ifc_report",
                        description="Search IFC Report.",
                        parameters={"type":"OBJECT", "properties":{"query":{"type":"STRING"}}, "required":["query"]}
                    )
                ])],
            )
        )
        response = chat.send_message(user_query)
        accumulated_context = []
        for _ in range(5):
            calls = [p.function_call for p in response.candidates[0].content.parts if p.function_call]
            if not calls:
                answer = response.text
                yield {"type": "thought", "content": "Verifying answer..."}
                if self._check_hallucination(answer, "\n".join(accumulated_context)):
                    yield {"type": "status", "content": "Hallucination Check: PASSED ✅"}
                    yield {"type": "answer", "content": answer}
                else:
                    yield {"type": "answer", "content": f"[Hallucination Warning] {answer}"}
                return
            
            responses = []
            for call in calls:
                yield {"type": "thought", "content": f"Searching: {call.args['query']}"}
                obs = search_ifc_report(call.args["query"])
                if self._grade_relevance(call.args["query"], obs):
                    yield {"type": "status", "content": "Context Relevance: HIGH ✅"}
                    accumulated_context.append(obs)
                else:
                    yield {"type": "status", "content": "Context Relevance: LOW ⚠️"}
                yield {"type": "observation", "content": obs}
                responses.append(Part.from_function_response(name=call.name, response={"result": obs}))
            response = chat.send_message(responses)
