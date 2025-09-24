#!/usr/bin/env python3
"""
Evaluation script for C++ to CUDA translation using vLLM
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CUDATranslationEvaluator:
    def __init__(self, model_name: str = "meta-llama/Llama-2-7b-chat-hf", max_tokens: int = 4096):
        """
        Initialize the evaluator with vLLM model
        
        Args:
            model_name: HuggingFace model name to use with vLLM
            max_tokens: Maximum tokens for generation
        """
        self.model_name = model_name
        self.max_tokens = max_tokens
        
        # Initialize vLLM
        logger.info(f"Loading model: {model_name}")
        self.llm = LLM(model=model_name)
        
        # Set up sampling parameters
        self.sampling_params = SamplingParams(
            temperature=0.1,  # Low temperature for more deterministic output
            max_tokens=max_tokens,
            stop=["```", "```cuda"],  # Stop at code block endings
            top_p=0.95
        )
    
    def load_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """Load entries from JSONL file"""
        entries = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        logger.info(f"Loaded {len(entries)} entries from {file_path}")
        return entries
    
    def create_prompt(self, entry: Dict[str, Any]) -> str:
        """
        Create evaluation prompt from entry
        
        Args:
            entry: Dictionary containing the conversation data
            
        Returns:
            Formatted prompt string
        """
        # Extract the user message (C++ code to translate)
        user_message = None
        for msg in entry.get("messages", []):
            if msg.get("role") == "user":
                user_message = msg.get("content", "")
                break
        
        if not user_message:
            raise ValueError("No user message found in entry")
        
        # Create the evaluation prompt
        prompt = f"""You are an expert CUDA programmer. Please evaluate the following C++ to CUDA translation task and provide your solution.

{user_message}

Please provide a complete CUDA program that follows all the requirements specified above."""
        
        return prompt
    
    def evaluate_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a single entry
        
        Args:
            entry: Dictionary containing the conversation data
            
        Returns:
            Dictionary with evaluation results
        """
        try:
            # Create prompt
            prompt = self.create_prompt(entry)
            
            # Generate response using vLLM
            outputs = self.llm.generate([prompt], self.sampling_params)
            generated_text = outputs[0].outputs[0].text.strip()
            
            # Extract the reference answer if available
            reference_answer = None
            for msg in entry.get("messages", []):
                if msg.get("role") == "assistant":
                    reference_answer = msg.get("content", "")
                    break
            
            result = {
                "id": entry.get("id", "unknown"),
                "index": entry.get("index", -1),
                "prompt": prompt,
                "generated_answer": generated_text,
                "reference_answer": reference_answer,
                "source_files": entry.get("source", {}),
                "success": True,
                "error": None
            }
            
        except Exception as e:
            logger.error(f"Error evaluating entry {entry.get('id', 'unknown')}: {str(e)}")
            result = {
                "id": entry.get("id", "unknown"),
                "index": entry.get("index", -1),
                "prompt": "",
                "generated_answer": "",
                "reference_answer": "",
                "source_files": entry.get("source", {}),
                "success": False,
                "error": str(e)
            }
        
        return result
    
    def evaluate_batch(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Evaluate multiple entries in batch
        
        Args:
            entries: List of entry dictionaries
            
        Returns:
            List of evaluation results
        """
        results = []
        
        logger.info(f"Evaluating {len(entries)} entries...")
        
        for i, entry in enumerate(entries):
            logger.info(f"Processing entry {i+1}/{len(entries)} (ID: {entry.get('id', 'unknown')})")
            result = self.evaluate_entry(entry)
            results.append(result)
        
        return results
    
    def save_results(self, results: List[Dict[str, Any]], output_file: str):
        """Save evaluation results to file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(json.dumps(result, indent=None) + '\n')
        
        logger.info(f"Results saved to {output_file}")
        
        # Print summary statistics
        total = len(results)
        successful = sum(1 for r in results if r["success"])
        failed = total - successful
        
        logger.info(f"Evaluation Summary:")
        logger.info(f"  Total entries: {total}")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        logger.info(f"  Success rate: {successful/total*100:.1f}%")

def main():
    parser = argparse.ArgumentParser(description="Evaluate C++ to CUDA translation using vLLM")
    parser.add_argument("input_file", help="Path to input JSONL file")
    parser.add_argument("--output", "-o", default="evaluation_results.jsonl", 
                       help="Output file for results (default: evaluation_results.jsonl)")
    parser.add_argument("--model", "-m", default="Qwen/Qwen2.5-7B-Instruct",
                       help="Model name for vLLM (default: Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--max-tokens", type=int, default=4096,
                       help="Maximum tokens for generation (default: 4096)")
    parser.add_argument("--limit", "-l", type=int, default=None,
                       help="Limit number of entries to evaluate (for testing)")
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.input_file).exists():
        logger.error(f"Input file not found: {args.input_file}")
        return 1
    
    # Initialize evaluator
    try:
        evaluator = CUDATranslationEvaluator(
            model_name=args.model,
            max_tokens=args.max_tokens
        )
    except Exception as e:
        logger.error(f"Failed to initialize evaluator: {str(e)}")
        return 1
    
    # Load entries
    try:
        entries = evaluator.load_jsonl(args.input_file)
        
        # Limit entries if specified
        if args.limit:
            entries = entries[:args.limit]
            logger.info(f"Limited to {len(entries)} entries for evaluation")
            
    except Exception as e:
        logger.error(f"Failed to load entries: {str(e)}")
        return 1
    
    # Run evaluation
    try:
        results = evaluator.evaluate_batch(entries)
        evaluator.save_results(results, args.output)
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        return 1
    
    logger.info("Evaluation completed successfully!")
    return 0

if __name__ == "__main__":
    exit(main())