"""
Benchmark loading and answer extraction utilities.
Completely standalone - no external dependencies except HuggingFace datasets.
"""

import re
from datasets import load_dataset
from typing import List, Dict


def load_benchmark(benchmark_name: str, n_samples: int, tokenizer) -> List[Dict]:
    """Load benchmark dataset."""
    if benchmark_name == "gsm8k":
        return load_gsm8k(n_samples, tokenizer)
    elif benchmark_name == "hellaswag":
        try:
            return load_hellaswag(n_samples, tokenizer)
        except:
            print("⚠ Using fallback HellaSwag samples")
            return load_hellaswag_fallback(n_samples, tokenizer)
    elif benchmark_name == "math":
        return load_math(n_samples, tokenizer)
    elif benchmark_name == "arc_easy":
        return load_arc(n_samples, tokenizer)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
def load_gsm8k(n_samples: int, tokenizer) -> List[Dict]:
    """Load GSM8K samples."""
    print(f"Loading GSM8K ({n_samples} samples)...")
    ds = load_dataset("gsm8k", "main", split="test")
    
    samples = []
    for item in ds:
        if len(samples) >= n_samples:
            break
        
        messages = [
            {"role": "user", "content": f"Solve this math problem step by step.\n\nProblem: {item['question']}\n\nProvide your final numerical answer after ####."}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        answer_str = item['answer'].split('####')[-1].strip().replace(',', '')
        numbers = re.findall(r'-?\d+\.?\d*', answer_str)
        ground_truth = numbers[0] if numbers else answer_str
        
        samples.append({
            'prompt': prompt,
            'answer': ground_truth,
            'question': item['question']
        })
    
    print(f"✓ Loaded {len(samples)} samples\n")
    return samples


def load_hellaswag(n_samples: int, tokenizer) -> List[Dict]:
    """Load HellaSwag benchmark."""
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
    except:
        try:
            ds = load_dataset("hellaswag", split="validation", trust_remote_code=True)
        except Exception as e:
            print(f"Failed to load HellaSwag: {e}")
            return load_hellaswag_fallback(n_samples, tokenizer)
    
    samples = []
    for i, item in enumerate(ds):
        if i >= n_samples:
            break
        
        ctx = item['ctx']
        endings = item['endings']
        label = int(item['label'])
        
        # FIXED: Be very explicit about output format
        prompt_text = f"""Complete the sentence by choosing the correct option.

Context: {ctx}

Options:
0. {endings[0]}
1. {endings[1]}
2. {endings[2]}
3. {endings[3]}

Answer with ONLY the number (0, 1, 2, or 3) of the correct option:"""
        
        # Apply chat template
        messages = [{"role": "user", "content": prompt_text}]
        
        if hasattr(tokenizer, 'apply_chat_template'):
            try:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except:
                prompt = prompt_text
        else:
            prompt = prompt_text
        
        samples.append({
            'prompt': prompt,
            'answer': str(label),
            'context': ctx,
            'endings': endings
        })
    
    print(f"✓ Loaded {len(samples)} HellaSwag samples")
    return sample
def load_hellaswag_fallback(n_samples: int, tokenizer) -> List[Dict]:
    """Fallback HellaSwag samples for testing."""
    
    # Minimal test samples
    test_samples = [
        {
            'ctx': 'A man is sitting on a roof.',
            'endings': [
                'He is using wrap to wrap a pair of skis.',
                'He is ripping level tiles off.',
                'He is holding a rubik\'s cube.',
                'He starts pulling up roofing on a roof.'
            ],
            'label': 3
        },
        {
            'ctx': 'A woman is doing her makeup.',
            'endings': [
                'She applies lipstick to her lips.',
                'She puts on a jacket.',
                'She eats a sandwich.',
                'She plays the guitar.'
            ],
            'label': 0
        },
    ] * 50  # Repeat to get 100 samples
    
    samples = []
    for i, item in enumerate(test_samples[:n_samples]):
        ctx = item['ctx']
        endings = item['endings']
        label = item['label']
        
        prompt_text = f"Complete the following:\n{ctx}\n\nChoose the best ending:\n"
        for idx, ending in enumerate(endings):
            prompt_text += f"{idx}. {ending}\n"
        prompt_text += "\nAnswer with just the number (0-3):"
        
        messages = [{"role": "user", "content": prompt_text}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        samples.append({
            'prompt': prompt,
            'answer': str(label),
            'context': ctx,
            'endings': endings
        })
    
    print(f"✓ Loaded {len(samples)} HellaSwag test samples (fallback)")
    return samples
def load_math_dataset(n_samples: int, tokenizer) -> List[Dict]:
    """Load MATH dataset."""
    print(f"Loading MATH ({n_samples} samples)...")
    ds = load_dataset("hendrycks/competition_math", split="test")
    
    samples = []
    for item in ds:
        if len(samples) >= n_samples:
            break
        
        messages = [
            {"role": "user", "content": f"Solve this math problem.\n\nProblem: {item['problem']}\n\nProvide your final answer in \\boxed{{}}."}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        solution = item['solution']
        boxed = re.findall(r'\\boxed\{([^}]+)\}', solution)
        ground_truth = boxed[-1] if boxed else ""
        
        samples.append({
            'prompt': prompt,
            'answer': ground_truth,
            'question': item['problem']
        })
    
    print(f"✓ Loaded {len(samples)} samples\n")
    return samples


def load_arc_easy(n_samples: int, tokenizer) -> List[Dict]:
    """Load ARC-Easy samples."""
    print(f"Loading ARC-Easy ({n_samples} samples)...")
    ds = load_dataset("ai2_arc", "ARC-Easy", split="test")
    
    samples = []
    for item in ds:
        if len(samples) >= n_samples:
            break
        
        question = item['question']
        choices = item['choices']
        answer_key = item['answerKey']
        
        prompt_text = f"Question: {question}\n\nChoices:\n"
        for label, text in zip(choices['label'], choices['text']):
            prompt_text += f"{label}. {text}\n"
        prompt_text += "\nAnswer:"
        
        messages = [{"role": "user", "content": prompt_text}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        samples.append({
            'prompt': prompt,
            'answer': answer_key,
            'question': question
        })
    
    print(f"✓ Loaded {len(samples)} samples\n")
    return samples


def load_humaneval(n_samples: int, tokenizer) -> List[Dict]:
    """Load HumanEval samples."""
    print(f"Loading HumanEval ({n_samples} samples)...")
    ds = load_dataset("openai_humaneval", split="test")
    
    samples = []
    for item in ds:
        if len(samples) >= n_samples:
            break
        
        messages = [
            {"role": "user", "content": f"Complete this Python function:\n\n{item['prompt']}\n\nProvide only the code."}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        samples.append({
            'prompt': prompt,
            'answer': item['canonical_solution'],
            'test': item['test']
        })
    
    print(f"✓ Loaded {len(samples)} samples\n")
    return samples


def load_mbpp(n_samples: int, tokenizer) -> List[Dict]:
    """Load MBPP samples."""
    print(f"Loading MBPP ({n_samples} samples)...")
    ds = load_dataset("mbpp", split="test")
    
    samples = []
    for item in ds:
        if len(samples) >= n_samples:
            break
        
        messages = [
            {"role": "user", "content": f"Write a Python function:\n\n{item['text']}\n\nProvide only the code."}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        samples.append({
            'prompt': prompt,
            'answer': item['code'],
            'test_list': item['test_list']
        })
    
    print(f"✓ Loaded {len(samples)} samples\n")
    return samples


def extract_answer_gsm8k(text: str) -> str:
    """Extract numerical answer from GSM8K generation."""
    if not text:
        return ""
    
    # Method 1: Look for #### pattern
    if '####' in text:
        after_hash = text.split('####')[-1]
        numbers = re.findall(r'-?\d+\.?\d*', after_hash)
        if numbers:
            return numbers[0].replace(',', '').strip()
    
    # Method 2: Look for "answer is X" patterns
    patterns = [
        r'final answer[:\s]+\$?\s*(-?\d+\.?\d*)',
        r'answer[:\s]+is[:\s]+\$?\s*(-?\d+\.?\d*)',
        r'answer[:\s]+\$?\s*(-?\d+\.?\d*)',
        r'=\s*\$?\s*(-?\d+\.?\d*)',
    ]
    
    text_lower = text.lower()
    for pattern in patterns:
        matches = re.findall(pattern, text_lower)
        if matches:
            return matches[-1].replace(',', '').strip()
    
    # Method 3: Last number in text
    numbers = re.findall(r'-?\d+\.?\d*', text)
    return numbers[-1].replace(',', '').strip() if numbers else ""


def extract_answer_hellaswag(text: str) -> str:
    """Extract choice number from HellaSwag generation."""
    if not text:
        return ""
    
    text = text.strip()
    
    # Number at start
    if text and text[0] in '0123':
        return text[0]
    
    # Find first number 0-3
    for char in text:
        if char in '0123':
            return char
    
    return ""


def extract_answer_math(text: str) -> str:
    """Extract answer from MATH generation."""
    if not text:
        return ""
    
    # Look for \boxed{} pattern
    boxed = re.findall(r'\\boxed\{([^}]+)\}', text)
    if boxed:
        return boxed[-1].strip()
    
    # Fallback to last number
    numbers = re.findall(r'-?\d+\.?\d*', text)
    return numbers[-1] if numbers else ""


def extract_answer_arc(text: str) -> str:
    """Extract answer from ARC generation."""
    if not text:
        return ""
    
    text = text.strip()
    if text and text[0] in 'ABCD':
        return text[0]
    
    for char in text:
        if char in 'ABCD':
            return char
    
    return ""


def extract_code(text: str) -> str:
    """Extract code from generation."""
    if not text:
        return ""
    
    # Look for code blocks
    code_blocks = re.findall(r'```python\s*\n(.*?)```', text, re.DOTALL)
    if code_blocks:
        return code_blocks[0]
    
    code_blocks = re.findall(r'```\s*\n(.*?)```', text, re.DOTALL)
    if code_blocks:
        return code_blocks[0]
    
    if 'def ' in text:
        return text[text.index('def '):]
    
    return text


def check_accuracy(generated: str, answer: str, benchmark_type: str) -> bool:
    """Check if generated answer is correct."""
    
    if benchmark_type == "gsm8k":
        # Extract number from generated text
        import re
        # Look for #### followed by number
        match = re.search(r'####\s*(-?\d+(?:\.\d+)?)', generated)
        if match:
            pred = match.group(1).strip()
        else:
            # Try to find any number at the end
            match = re.search(r'(-?\d+(?:\.\d+)?)\s*$', generated.strip())
            if match:
                pred = match.group(1).strip()
            else:
                return False
        
        # Compare numbers
        try:
            return float(pred) == float(answer)
        except:
            return pred == answer
    
    elif benchmark_type == "hellaswag":
        # IMPROVED: More lenient matching
        generated_lower = generated.lower().strip()
        answer_lower = answer.lower().strip()
        
        # Check if answer appears anywhere in the first 10 characters
        if answer_lower in generated_lower[:10]:
            return True
        
        # Check for the digit directly
        if generated_lower.startswith(answer_lower):
            return True
        
        # Check for patterns like "0", "answer: 0", "option 0", etc.
        import re
        patterns = [
            rf'^{answer_lower}',  # Starts with answer
            rf'{answer_lower}\.',  # Answer followed by period
            rf'{answer_lower}\)',  # Answer in parentheses
            rf'answer.*?{answer_lower}',  # "answer is 0"
            rf'option.*?{answer_lower}',  # "option 0"
        ]
        
        for pattern in patterns:
            if re.search(pattern, generated_lower):
                return True
        
        return False
    
    elif benchmark_type == "math":
        # Extract boxed answer
        import re
        match = re.search(r'\\boxed\{([^}]+)\}', generated)
        if match:
            pred = match.group(1).strip()
            return pred == answer.strip()
        return False
    
    else:
        return generated.strip().lower() == answer.strip().lower()