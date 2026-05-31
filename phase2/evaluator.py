"""
phase2/evaluator.py

Evaluates the Phase 1 RAG pipeline using RAGAS and Gemini 2.0 Flash as a Judge.

This script:
1. Loads the pre-built Phase 1 components (FAISS/Qdrant, Embedder, Generator).
2. Loads the evaluation dataset (Question/Ground Truth pairs).
3. Runs the RAG pipeline for each question to collect retrieved context and generated answers.
4. Uses RAGAS to compute metrics: Context Precision, Context Recall, Faithfulness, and Answer Relevance.
5. Outputs the results as a summary and saves detailed scores to a CSV.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv

# Ensure we can import from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()

from phase1.embedder import get_genai_client
from phase1.faiss_store import load_faiss_index
from phase1.retriever import retrieve
from phase1.generator import generate_answer

# RAGAS imports
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
# --- Configuration ---
EVAL_DATASET_FILE = "data/eval_dataset.json"
RESULTS_OUTPUT_FILE = "data/eval_results.csv"
MODEL_NAME = "gemini-2.0-flash"
EMBEDDING_MODEL = "text-embedding-005"

def prepare_ragas_dataset(dataset_list, genai_client, faiss_index, faiss_metadata):
    """
    Runs the RAG pipeline for each question in the dataset and returns
    a dictionary formatted for RAGAS evaluation.
    """
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print(f"Running RAG pipeline for {len(dataset_list)} questions...")

    for i, item in enumerate(dataset_list):
        question = item["question"]
        ground_truth = item["ground_truth"]
        
        print(f"[{i+1}/{len(dataset_list)}] Processing: {question[:50]}...")

        # 1. Retrieval (Using FAISS as the default for evaluation)
        retrieval_results = retrieve(
            query=question,
            store="faiss",
            faiss_index=faiss_index,
            faiss_metadata=faiss_metadata,
            top_k=5
        )
        
        # Format contexts as a list of strings (required by RAGAS)
        context_strings = [res["text"] for res in retrieval_results]
        # 2. Generation (list context for multimodal image chunks)
        answer = generate_answer(question, retrieval_results, genai_client)

        # Collect data
        questions.append(question)
        answers.append(answer)
        contexts.append(context_strings)
        ground_truths.append(ground_truth)

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }

def run_evaluation():
    # 1. Load Phase 1 resources
    print("Initializing Phase 1 resources...")
    genai_client = get_genai_client()
    faiss_index, faiss_metadata = load_faiss_index()

    # 2. Load Evaluation Dataset
    if not os.path.exists(EVAL_DATASET_FILE):
        print(f"Error: Evaluation dataset not found at {EVAL_DATASET_FILE}")
        return

    with open(EVAL_DATASET_FILE, "r") as f:
        eval_data = json.load(f)

    # 3. Collect RAG responses
    rag_data = prepare_ragas_dataset(eval_data, genai_client, faiss_index, faiss_metadata)
    dataset = Dataset.from_dict(rag_data)

    # 4. Setup RAGAS Evaluator (Gemini)
    print("\nSetting up RAGAS evaluator (using Gemini as Judge)...")
    
    # For legacy metrics, we use the Langchain wrappers
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings

    llm = LangchainLLMWrapper(ChatVertexAI(model_name=MODEL_NAME))
    embeddings = LangchainEmbeddingsWrapper(VertexAIEmbeddings(model_name=EMBEDDING_MODEL))

    # 5. Run RAGAS Evaluation
    print("Evaluating metrics with RAGAS (this may take a minute)...")
    
    result = evaluate(
        dataset=dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=llm,
        embeddings=embeddings,
    )

    # 6. Process and Display Results
    print("\n" + "="*50)
    print("RAG EVALUATION RESULTS")
    print("="*50)
    
    df = result.to_pandas()
    print(df.mean(numeric_only=True))
    
    # Save detailed results to CSV
    df.to_csv(RESULTS_OUTPUT_FILE, index=False)
    print(f"\nDetailed results saved to: {RESULTS_OUTPUT_FILE}")
    print("="*50)

if __name__ == "__main__":
    run_evaluation()
