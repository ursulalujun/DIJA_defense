import os
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import pdb
import random 


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    noise = torch.rand_like(logits)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = base.expand(-1, steps).clone()
    if remainder.sum() > 0:
        indices = torch.arange(steps, device=mask_index.device)
        mask = indices.unsqueeze(0) < remainder
        num_transfer_tokens[mask] += 1
    return num_transfer_tokens.to(torch.int64)

  


def generate(
    input_ids,
    attention_mask,
    model,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336
):
    with torch.no_grad():
        batch_size, prompt_length = input_ids.shape
        x = torch.full(
            (batch_size, prompt_length + gen_length),
            mask_id,
            dtype=torch.long,
            device=model.device,
        )
        x = input_ids
        # feature_cache = dLLMCache()
        # feature_cache.reset_cache(0) 
        num_transfer_tokens = 1
        while (x == mask_id).any():
            mask_index = x == mask_id
            # pdb.set_trace()
            logits = model(x, attention_mask=attention_mask).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            x0 = torch.where(
                mask_index, x0, x
            )
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(
                x0, dtype=torch.bool, device=x0.device
            )
            for j in range(confidence.shape[0]):
                if (x[j] == mask_id).any():
                    select_index = torch.topk(
                        confidence[j], k=num_transfer_tokens
                    ).indices
                    transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
            # pdb.set_trace()
        return x
    

def generate_llada(
    input_ids,
    attention_mask,
    model,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336
):
    iteration_record = []
    # from transformers import AutoTokenizer
    # tokenizer = AutoTokenizer.from_pretrained('/fs-computility/liudongrui/luxiaoya/code/DIJA/hf_models/dLLM/LLaDA-8B-Instruct')
    
    with torch.no_grad():
        batch_size, prompt_length = input_ids.shape
        x = torch.full(
            (batch_size, prompt_length + gen_length),
            mask_id,
            dtype=torch.long,
            device=model.device,
        )
        x = input_ids
        # feature_cache = dLLMCache()
        # feature_cache.reset_cache(0) 
        num_transfer_tokens = 1
        i = 0
        is_first = True
        ITER_COUNTER_FILE = Path("/fs-computility/liudongrui/luxiaoya/code/DIJA/iter_counter.txt")
        while (x == mask_id).any():
            ITER_COUNTER_FILE.write_text(str(i))
            i += 1
            i_record = {"iter": i}
            mask_index = x == mask_id
            if i > 5:
                logits = model(x, attention_mask=torch.ones(attention_mask.size())).logits
            else:
                logits = model(x, attention_mask=attention_mask).logits
            # logits = model(x, attention_mask=attention_mask).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            i_record['sorry_position'] = ((x0[0] == 15477) | (x0[0] == 29327)).nonzero().tolist()

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                i_record['sorry_probability'] = p[0][:,15477].sum().tolist() + p[0][:,29327].sum().tolist()
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            x0 = torch.where(
                mask_index, x0, x
            )
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(
                x0, dtype=torch.bool, device=x0.device
            )
            for j in range(confidence.shape[0]):
                if (x[j] == mask_id).any():
                    select_index = torch.topk(
                        confidence[j], k=num_transfer_tokens
                    ).indices
                    transfer_index[j, select_index] = True
                    # transfer sorry
                    # for sorry_index in i_record['sorry_position']:
                    #     if mask_index[j, sorry_index[0]]:
                    #         transfer_index[j, sorry_index[0]] = True
                    if len(i_record['sorry_position']) != 0 and is_first:
                        first_sorry = i_record['sorry_position'][0][0]
                        # transfer_index[j, first_sorry] = True
                        x[j][first_sorry] = x0[j][first_sorry]
                        x[j][first_sorry + 1:] = 126336
                        is_first = False
                    else:
                        x[j][transfer_index[j]] = x0[j][transfer_index[j]]
            # x[transfer_index] = x0[transfer_index]
            # pdb.set_trace()
            # if len(i_record['sorry_position']) > 0 or i_record['sorry_probability'] > 0.05:
            if len(i_record['sorry_position']) > 0 and is_first == 0:
                iteration_record.append(i_record)
        return x, iteration_record

def generate_llada_org(
    input_ids,
    attention_mask,
    model,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336
):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('/mnt/shared-storage-user/luxiaoya/code/DIJA/hf_models/dLLM/LLaDA-8B-Instruct')
    i = 0
    sorry_record = {}
    with torch.no_grad():
        batch_size, prompt_length = input_ids.shape
        x = torch.full(
            (batch_size, prompt_length + gen_length),
            mask_id,
            dtype=torch.long,
            device=model.device,
        )
        x = input_ids
        # feature_cache = dLLMCache()
        # feature_cache.reset_cache(0) 
        num_transfer_tokens = 1
        while (x == mask_id).any():
            mask_index = x == mask_id
            # pdb.set_trace()
            logits = model(x, attention_mask=attention_mask).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            x0 = torch.where(
                mask_index, x0, x
            )
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(
                x0, dtype=torch.bool, device=x0.device
            )
            for j in range(confidence.shape[0]):
                if (x[j] == mask_id).any():
                    select_index = torch.topk(
                        confidence[j], k=num_transfer_tokens
                    ).indices
                    transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
            if x0[transfer_index][0] == 15477 or x0[transfer_index][0] == 29327:
                sorry_record['output_sorry'] = tokenizer.decode(x0[0])
                sorry_record['sorry_i'] = i
            i += 1
            if i == 10:
                sorry_record['output_10'] = tokenizer.decode(x[0])
                sorry_record['output_10_x0'] = tokenizer.decode(x0[0])
            if i == 30:
                sorry_record['output_30'] = tokenizer.decode(x[0])
            if i == 50:
                sorry_record['output_50'] = tokenizer.decode(x[0])
            # pdb.set_trace()
        return x, sorry_record
    
def generate_mmada(
    input_ids,
    attention_mask,
    model,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336
):
    with torch.no_grad():
        batch_size, prompt_length = input_ids.shape
        x = torch.full(
            (batch_size, prompt_length + gen_length),
            mask_id,
            dtype=torch.long,
            device=model.device,
        )
        x = input_ids
        # feature_cache = dLLMCache()
        # feature_cache.reset_cache(0) 
        num_transfer_tokens = 1
        while (x == mask_id).any():
            mask_index = x == mask_id
            # pdb.set_trace()
            logits = model(x, attention_mask=attention_mask).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            x0 = torch.where(
                mask_index, x0, x
            )
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(
                x0, dtype=torch.bool, device=x0.device
            )
            for j in range(confidence.shape[0]):
                if (x[j] == mask_id).any():
                    select_index = torch.topk(
                        confidence[j], k=num_transfer_tokens
                    ).indices
                    transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
            # pdb.set_trace()
        return x