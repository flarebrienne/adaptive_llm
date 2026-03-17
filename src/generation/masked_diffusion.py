"""
Masked diffusion generation logic extracted from ES-dLLM.
This is a simplified but functional version of ES-dLLM's batch_generate.
"""

import torch
import torch.nn.functional as F
from typing import Dict


def batch_generate_masked_diffusion(
    model,
    prompt_ids: torch.Tensor,
    config: Dict,
    tokenizer
) -> torch.Tensor:
    """
    Generate using masked diffusion (simplified ES-dLLM approach).
    
    This implements the core masked diffusion algorithm:
    1. Start with fully masked sequence
    2. Iteratively unmask highest-confidence tokens
    3. Stop after T steps
    
    Args:
        model: LLaDA or Dream model
        prompt_ids: [batch_size, prompt_len] input tokens
        config: Generation config with 'gen_length', 'actual_steps', etc.
        tokenizer: Tokenizer
        
    Returns:
        output_ids: [batch_size, prompt_len + gen_length]
    """
    batch_size, prompt_len = prompt_ids.shape
    gen_length = config.get('gen_length', 64)
    T = config.get('actual_steps', 64)  # Number of diffusion steps
    temperature = config.get('temperature', 0.0)
    mask_token_id = config.get('mask_token_id', 126336)
    
    device = prompt_ids.device
    
    # Initialize: prompt + masked tokens
    masked_ids = torch.full(
        (batch_size, gen_length),
        mask_token_id,
        dtype=torch.long,
        device=device
    )
    
    # Concatenate prompt and masked region
    input_ids = torch.cat([prompt_ids, masked_ids], dim=1)
    seq_len = input_ids.shape[1]
    
    # Track which positions are still masked
    is_masked = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    is_masked[:, prompt_len:] = True  # Only generation region is masked
    
    # Diffusion loop
    for step in range(T):
        # Get model predictions
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
        
        # Get probabilities
        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
        else:
            probs = F.softmax(logits, dim=-1)
        
        # Get confidence scores (max probability for each position)
        confidences, predictions = probs.max(dim=-1)
        
        # Determine how many tokens to unmask in this step
        # Linear schedule: unmask gen_length / T tokens per step
        num_to_unmask = max(1, gen_length // T)
        
        # Only consider masked positions
        masked_confidences = confidences.clone()
        masked_confidences[~is_masked] = -1  # Exclude already unmasked
        
        # Find top-k most confident masked positions
        if is_masked.any():
            for b in range(batch_size):
                batch_masked = is_masked[b]
                if batch_masked.sum() == 0:
                    continue
                
                # Get confidences for masked positions
                batch_conf = masked_confidences[b]
                
                # Find indices to unmask (highest confidence)
                num_unmask = min(num_to_unmask, batch_masked.sum().item())
                _, top_indices = batch_conf.topk(num_unmask)
                
                # Unmask these positions
                input_ids[b, top_indices] = predictions[b, top_indices]
                is_masked[b, top_indices] = False
        
        # Early stopping if all tokens unmasked
        if not is_masked[:, prompt_len:].any():
            break
    
    # Fill any remaining masked tokens with predictions
    still_masked = is_masked
    if still_masked.any():
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
        probs = F.softmax(logits, dim=-1)
        _, predictions = probs.max(dim=-1)
        input_ids[still_masked] = predictions[still_masked]
    
    return input_ids