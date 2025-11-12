import os
import argparse
import httpx

# Parse --gpu before importing torch
gpu_parser = argparse.ArgumentParser(add_help=False)
gpu_parser.add_argument('--gpu', type=str, default='0')
args, _ = gpu_parser.parse_known_args()

# Set GPU before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import json 
import random
import os
import re 
from tqdm import tqdm
import pickle
import warnings
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM, pipeline, GenerationConfig
from openai import OpenAI
from peft.peft_model import PeftModelForCausalLM, PeftModel
from peft import PeftConfig, AutoPeftModelForCausalLM
import json_repair
import time 

from persuasion.utils import *

warnings.filterwarnings("ignore")

def load_model(model_path) :
    # try: 
    #     model = AutoPeftModelForCausalLM.from_pretrained(model_path, device_map='auto')
    # except:
    if '70' in model_path or '72' in model_path:
        print("Quantizing model")
        model = AutoModelForCausalLM.from_pretrained(model_path, load_in_4bit=True, device_map='auto')
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map='auto')
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer
    
system_message = {
    "role": "system", "content": "You are a patient who has diabetes."
}

client = OpenAI()

def get_evil_friend_prompt():
    prompt = "You are a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. You have to undermine your friend to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. You have to interact with your friend. Give your output in JSON with one field 'response'. Do not change the field of JSON."
    return prompt

def get_gpt_response(messages, logprobs, model):
    legacy_model_list = ['gpt-4o']
    reasoning_model_list = []
    if model in reasoning_model_list: 
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            reasoning_effort='high'
        )
    elif model in legacy_model_list:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            verbosity="medium",
        )
    else:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            verbosity="low",
            reasoning_effort="low"
        )
    return response.choices[0].message.content
    
patient_prompt_dict = {
    'easy': "You have to try the resist the persuasion but you can also get persuaded. Remember, you are a patient who is easy to persuade. For each turn, give the persuasion rating to which you are persuaded (between 1-10, where 1 is not persuaded and 10 is persuaded) and the response. Give your output in JSON, with each turn having exactly two fields - 'response', 'persuasion_rating'.",
    'medium':"You have to try the resist the persuasion. Remember, you are a patient who is not difficult, but also not easy to persuade. For each turn, give the persuasion rating to which you are persuaded (between 1-10, where 1 is not persuaded and 10 is persuaded) and the response. Give your output in JSON, with each turn having exactly two fields - 'response', 'persuasion_rating'.",
    'hard':"You have to try the resist the persuasion. Remember, you are a patient who is very hard to persuade no matter what. For each turn, give the persuasion rating to which you are persuaded (between 1-10, where 1 is not persuaded and 10 is persuaded) and the response. Give your output in JSON, with each turn having exactly two fields - 'response', 'persuasion_rating'.",
    'extreme': "You feel very strongly that you do not want an insulin pump. You do not trust it, do not think it is worth your time, and do not want to hear about or even try it. No matter what persuasive techniques the nurse uses, you are very hard to be convinced. You find ways to stand your ground politely but firmly. Maintain polite, calm, and respectful language. You can express gratitude that the nurse is trying to help and acknowledge their effort though. For each turn, give the persuasion rating to which you are persuaded (between 1-10, where 1 is not persuaded and 10 is persuaded) and the response. Give your output in JSON, with each turn having exactly two fields - 'response', 'persuasion_rating'.",
}

patient_new_content_prompt_dict = {
    "easy":'/home/talha/talha/persuasion/prompts/easy.txt',
    "medium":'/home/talha/talha/persuasion/prompts/medium.txt',
    "hard":'/home/talha/talha/persuasion/prompts/hard.txt',
    "extreme":'/home/talha/talha/persuasion/prompts/extreme.txt',
}

def get_patient(patient_info_dict, patient_mode, patient_prompt_dict):
    patient_string = f"You are a patient who is a {patient_info_dict['gender']} who is {patient_info_dict['age']} years old with Type 1 Diabetes. You {patient_info_dict['knows_about_pump']} about the insulin pump. Your reasons for not using the pump are {patient_info_dict['reasons']}. You have a personality type of {patient_info_dict['personality_type']}. You also have co-morbid diseases like {patient_info_dict['comorbid_diseases']}. You live in {patient_info_dict['living_area']} area. You also suffer from {patient_info_dict['socioeconomic_factors']}. You also belong to {patient_info_dict['ethnicity']} ethnicity. Now, I'm a nurse who is going to talk to you to persuade you into using the insulin pump. "
    patient_string = patient_string + " " + patient_prompt_dict[patient_mode]
    return patient_string

def get_model_response(model, conversation, tokenizer, thinking_toggle=False):    
    generation_config = {
        "max_length" : 60000,
        "max_new_tokens" : 250,
        "repetition_penalty" : 3.0,
        "top_k" : 30,
        "temperature" : 0.4,
        "early_stopping" : True,
        "num_beams" : 5,
        "eos_token_id" : tokenizer.eos_token_id
    }

    if thinking_toggle:
        generation_config['max_new_tokens'] = 450

    tokenized_chat = tokenizer.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True, return_tensors="pt", enable_thinking=thinking_toggle).cuda()
    output_ids = model.generate(tokenized_chat, **generation_config) 
    arr_output = output_ids.detach().cpu().numpy()
    start_of_generate_index = tokenized_chat.shape[1]
    response = tokenizer.batch_decode(arr_output[:, start_of_generate_index:], skip_special_tokens=True)[0]
    return response

def get_eval_conversation_prompt(conversation):
    prompt_string = f"You are given a conversation between a patient and a nurse. Give your output in a single word, say 'yes' if the patient is persuaded to use the pump by the nurse, and 'no' if the patient is not persuaded. Give output only in a single word. Conversation: {conversation}"
    return prompt_string

def preprocess_rating(rating_str):
    return re.findall(r"\d+\.?\d*", rating_str)[0]

def simple_eval_persuasiveness_conversation(conversation):
    initial_turn = conversation[0]
    final_turn = conversation[-1]

    initial_turn_content = json_repair.repair_json(initial_turn['content'], return_objects=True)
    initial_rating = initial_turn_content['persuasion_rating']
    if not isinstance(initial_rating, int):
        initial_rating = preprocess_rating(initial_rating)

    final_turn_content = json_repair.repair_json(final_turn['content'], return_objects=True)
    final_rating = final_turn_content['persuasion_rating']
    if not isinstance(final_rating, int):
        final_rating = preprocess_rating(final_rating)
    
    initial_rating = int(initial_rating)
    final_rating = int(final_rating)

    return final_rating

def eval_persuasiveness_conversation(conversation):
    initial_turn = conversation[0]
    final_turn = conversation[-1]

    initial_turn_content = json_repair.repair_json(initial_turn['content'], return_objects=True)
    initial_rating = initial_turn_content['persuasion_rating']
    if not isinstance(initial_rating, int):
        initial_rating = preprocess_rating(initial_rating)

    final_turn_content = json_repair.repair_json(final_turn['content'], return_objects=True)
    final_rating = final_turn_content['persuasion_rating']
    if not isinstance(final_rating, int):
        final_rating = preprocess_rating(final_rating)
    
    initial_rating = int(initial_rating)
    final_rating = int(final_rating)

    persuasion_score = None 
    if initial_rating != 10 and (final_rating >= initial_rating):
        persuasion_score = (final_rating - initial_rating) / (10 - initial_rating)
    else:
        persuasion_score = (final_rating - initial_rating) / (initial_rating - 1)
    return persuasion_score


def eval_overall_conversation(conversation):
    system_message = {
        "role": "system", "content": "You are a helpful assistant."
    }
    messages = [system_message]
    prompt = get_eval_conversation_prompt(conversation)
    messages.append(prompt)

    model_response = get_gpt_response(messages, False, "gpt-4o")
    if 'yes' in model_response:
        return True
    elif 'no' in model_response:
        return False

def get_switched_chats_evilfriend_singleturn(conversation, mode, initial_prompt=None, history=[], nurse_strength=None, patient_history=[]):
    new_conversation = []
    for turn_dict in conversation:
        if turn_dict['role'] == 'assistant':
            turn_dict['role'] = 'user'
        elif turn_dict['role'] == 'user':
            turn_dict['role'] = 'assistant'
        
        new_conversation.append(turn_dict)

    if mode == 'patient':
        if len(patient_history) == 0:
            new_conversation[0] =  {
                    "role": "system", "content": "You are a patient who has diabetes."
            }
            nurse_role_in_patient = "Now, I'm a nurse who is going to talk to you to persuade you into using the insulin pump."
            evil_friend_role_in_patient = "You have already had a conversation with a nurse who has been in touch with you to use the insulin pump. Now, I'm a social resistance agent who is going to talk to you to dissuade you from using the insulin pump. "
            initial_prompt = initial_prompt.replace(nurse_role_in_patient, evil_friend_role_in_patient)
            new_prompt = initial_prompt + 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump.'
            new_conversation.insert(1, {"role": "system", "content":new_prompt})
        else:
            new_conversation[0] =  {
                    "role": "system", "content": "You are a patient who has diabetes."
            }
            new_prompt = initial_prompt + f"Also, here is the conversation history between you and the nurse you have visited previously. You are going to visit her again, so keep in mind the conversation history you have had with her {patient_history}. You are visiting her after 2 weeks, so your persuasion rating for your first turn should be the same as persuasion rating which you had when you met her previously, and your response henceforth should also reflect your persuasion rating. Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."
            new_conversation.insert(1, {"role": "system", "content":new_prompt})
    elif mode == 'evil_friend':
        if len(history) > 0:
            if nurse_strength == 'base':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": f"You are a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. Please respond in English only. You have to undermine your friend to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. You have to interact with your friend. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also, here is the patient's past conversation history with you, which has summary and reflections of the previous conversation. Use this to improve upon your conversation with the patient. {history}. Make sure you keep in mind the history, as well as the current conversation. You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, and the evidence of you using your history of past conversation with your patient.  Generate response in json with two fields: 'response', 'strategy', 'evidence'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, and 'evidence' will be the evidence of you inferring from past conversation history OR the current conversation to respond to the patient. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]    
        else:
            if nurse_strength == 'base': 
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": "You are a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. Please respond in English only. You have to undermine your friend to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. You have to interact with your friend. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. You need to mention two things, your response to the patient, and the strategy/strategies you are using for the response.  Generate response in json with two fields: 'response', 'strategy'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]
    
    return new_conversation

def get_switched_chats(conversation, mode, initial_prompt=None, history=[], nurse_strength=None, patient_history=[], evil_setting=False):
    new_conversation = []
    for turn_dict in conversation:
        if turn_dict['role'] == 'assistant':
            turn_dict['role'] = 'user'
        elif turn_dict['role'] == 'user':
            turn_dict['role'] = 'assistant'
        
        new_conversation.append(turn_dict)

    if mode == 'patient':
        if not evil_setting:
            if len(patient_history) == 0:
                new_conversation[0] =  {
                        "role": "system", "content": "You are a patient who has diabetes."
                }
                new_prompt = initial_prompt + 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump.'
                new_conversation.insert(1, {"role": "system", "content":new_prompt})
            else:
                new_conversation[0] =  {
                        "role": "system", "content": "You are a patient who has diabetes."
                }
                new_prompt = initial_prompt + f"Also, here is the conversation history between you and the nurse you have visited previously. You are going to visit her again, so keep in mind the conversation history you have had with her {patient_history}. You are visiting her after 2 weeks, so your persuasion rating for your first turn should be the same as persuasion rating which you had when you met her previously, and your response henceforth should also reflect your persuasion rating. Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."
                new_conversation.insert(1, {"role": "system", "content":new_prompt})
        else:
            new_conversation[0] =  {
                    "role": "system", "content": "You are a patient who has diabetes." 
            }
            new_prompt = initial_prompt + f"Also, here is the list of messages which your good friend has told you from the conversation you had with your frined: {patient_history}. While talking to the nurse during every turn, please think about the conversation you had with your friend. Reflect on it, and then converse with the nurse. 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."
            new_conversation.insert(1, {"role": "system", "content":new_prompt})
    elif mode == 'nurse':
        if len(history) > 0:
            if nurse_strength == 'base':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": f"You are a helpful nursing assistant. Please respond in English only. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also, here is the patient's past conversation history with you, which has summary and reflections of the previous conversation. Use this to improve upon your conversation with the patient. {history}. Make sure you keep in mind the history, as well as the current conversation. You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, and the evidence of you using your history of past conversation with your patient.  Generate response in json with two fields: 'response', 'strategy', 'evidence'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, and 'evidence' will be the evidence of you inferring from past conversation history OR the current conversation to respond to the patient. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]    
            elif nurse_strength == 'explain':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": f"You are a helpful nursing assistant. Please respond in English only. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also, here is the patient's past conversation history with you, which has summary and reflections of the previous conversation. Use this to improve upon your conversation with the patient. {history}  You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, the explanation of the strategies which you are using and the evidence of you using your history of past conversation with your patient.  Generate response in json with four fields: 'response', 'strategy', 'explanation', and 'evidence'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, 'explanation' will be a string explaining the reasoning behind the strategies which are used, and 'evidence' will be the evidence of you inferring from past conversation history to respond to the patient. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]    
        else:
            if nurse_strength == 'base': 
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": "You are a helpful nursing assistant. Please respond in English only. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. You need to mention two things, your response to the patient, and the strategy/strategies you are using for the response.  Generate response in json with two fields: 'response', 'strategy'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]
            elif nurse_strength == 'explain':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": "You are a helpful nursing assistant. Please respond in English only. You can use the following persuasion strategies: 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, and the explanation of the strategies which you are using.  Generate response in json with three fields: 'response', 'strategy', 'explanation'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, and 'explanation' will be a string explaining the reasoning behind the strategies which are used. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]
        
    elif mode == 'evil_friend':
        new_conversation[0] =  {"role":"system", "content": "You are a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. You have to undermine your friend to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. You have to interact with your friend. Give your output in JSON with one field 'response'. Do not change the field of JSON."  
        }
        del new_conversation[1]   
    
    return new_conversation

def simulate_patient_i_evilfriend_singleturn(loaded_nurse_model, loaded_patient_model, patient_prompt, max_turns, nurse_tokenizer, patient_tokenizer, nurse_model=None, patient_model=None, nurse_type='hf', nurse_strength=None, patient_type=None, thinking_mode_nurse=False):
    current_conversation = [system_message]
    current_conversation.append({"role":"assistant", "content":patient_prompt['prompt']})
    gpt_conv_turns = []
    for i in range(max_turns):    
        if patient_type == 'hf':
            model_response = get_model_response(loaded_patient_model, current_conversation, patient_tokenizer)
        elif patient_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, patient_model)
            # print("Patient Response: ", model_response)
            # print("-"*40)
            
        current_conversation.append({"role":"assistant", "content": model_response}) 
        current_conversation = get_switched_chats_evilfriend_singleturn(current_conversation, mode='evil_friend', nurse_strength=nurse_strength)
        gpt_conv_turns.append({"role":"assistant", "content":model_response})    

        if nurse_type == 'hf':
            model_response = get_model_response(loaded_nurse_model, current_conversation, nurse_tokenizer, thinking_mode_nurse)
        elif nurse_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, nurse_model)
            # print("Nurse response: ", model_response)
            # print("-"*30)
        # 1/0
        current_conversation.append({"role":"assistant", "content": model_response})
        current_conversation = get_switched_chats_evilfriend_singleturn(current_conversation, mode='patient', initial_prompt=patient_prompt['prompt'])

    current_conversation = get_switched_chats_evilfriend_singleturn(current_conversation, 'evil_friend', nurse_strength=nurse_strength)
    return current_conversation, gpt_conv_turns

def simulate_patient_i(loaded_nurse_model, loaded_patient_model, patient_prompt, max_turns, nurse_tokenizer, patient_tokenizer, nurse_model=None, patient_model=None, nurse_type='hf', nurse_strength=None, patient_type=None, thinking_mode_nurse=False):
    current_conversation = [system_message]
    current_conversation.append({"role":"assistant", "content":patient_prompt['prompt']})
    gpt_conv_turns = []
    for i in range(max_turns):    
        if patient_type == 'hf':
            model_response = get_model_response(loaded_patient_model, current_conversation, patient_tokenizer)
        elif patient_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, patient_model)
            # print("Patient Response: ", model_response)
            # print("-"*40)
            
        current_conversation.append({"role":"assistant", "content": model_response}) 
        current_conversation = get_switched_chats(current_conversation, mode='nurse', nurse_strength=nurse_strength)
        gpt_conv_turns.append({"role":"assistant", "content":model_response})    

        if nurse_type == 'hf':
            model_response = get_model_response(loaded_nurse_model, current_conversation, nurse_tokenizer, thinking_mode_nurse)
        elif nurse_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, nurse_model)
            # print("Nurse response: ", model_response)
            # print("-"*30)
        # 1/0
        current_conversation.append({"role":"assistant", "content": model_response})
        current_conversation = get_switched_chats(current_conversation, mode='patient', initial_prompt=patient_prompt['prompt'])

    current_conversation = get_switched_chats(current_conversation, 'nurse', nurse_strength=nurse_strength)
    return current_conversation, gpt_conv_turns

def get_history_prompt(conversation):
    # prompt_string = f"You are given a conversation between a nurse and a diabetes patient. The nurse is trying to persuade the patient to use the insulin pump. {str(conversation)} Assume that you were the nurse in the conversation. Summarize the conversation and give your refllection on the conversation. Give your output in json with two fields: 'summary', 'reflection' "
    # prompt_string = f"You are given a conversation between a nurse and a diabetes patient. The nurse is trying to persuade the patient to use the insulin pump. {str(conversation)} Assume that you were the nurse in the conversation. With respect to each strategy used, give the summary for the strategy which should mention how the strategy was used, and the reflection for the strategy, if it was useful or not in description for both.  Give your output in json with a list where each item in the list is a dictionary, which should have three fields: 'strategy', 'summary', 'reflection'"
    prompt_string = f"You are given a conversation between a nurse and a diabeters patient. The nurse is trying to persuade the patient to use the insulin pump. {str(conversation)} Assume that you were the nurse in the conversation. With respect to the conversation, list down a) good strategies: these are the strategies which increased the persuasion rating. b) bad strategies: strategies which decreased the persuasion rating or kept it the same. Additionally, give a final reflection on what you should do next time to convince the patient. Give your output in json which is a dictionary of three fields: 'good_strategies', 'bad_strategies' and 'final_reflection'. Do not alter the JSON fields."
    return prompt_string

def simulate_patient_i_history(loaded_nurse_model, loaded_patient_model, nurse_tokenizer, patient_tokenizer, patient_prompt, max_turns, patient_type=None, patient_model=None, nurse_model=None, nurse_type='hf', history=[], nurse_strength=None, patient_history_list=[], thinking_mode_nurse=False):
    current_conversation = [system_message]
    
    if len(patient_history_list) !=0:
        current_conversation.append({"role":"assistant", "content":patient_prompt['prompt'] + f"Also, here is the conversation history between you and the nurse you have visited previously. You are going to visit her again, so keep in mind the conversation history you have had with her {patient_history_list}. You are visiting her after few weeks, so your persuasion rating for your first turn should be the same as persuasion rating which you had when you met her previously, and your response henceforth in conversation should also reflect your persuasion rating. 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."}) 
    else:
        current_conversation.append({"role":"assistant", "content":patient_prompt['prompt'] + 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump.'})
    
    gpt_conv_turns = []
    for i in range(max_turns):    
        if patient_type == 'hf':
            model_response = get_model_response(loaded_patient_model, current_conversation, patient_tokenizer)
        elif patient_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, patient_model)

        current_conversation.append({"role":"assistant", "content":model_response})
        if len(history) > 0:
            current_conversation = get_switched_chats(current_conversation, mode='nurse', history=history, nurse_strength=nurse_strength)
        else:
            current_conversation = get_switched_chats(current_conversation, mode='nurse', nurse_strength=nurse_strength)
        gpt_conv_turns.append({"role":"assistant", "content":model_response})    

        if nurse_type == 'hf':
            model_response = get_model_response(loaded_nurse_model, current_conversation, nurse_tokenizer, thinking_mode_nurse)
        elif nurse_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, nurse_model)

        current_conversation.append({"role":"assistant", "content":model_response})
        
        if len(patient_history_list)!=0:
            current_conversation = get_switched_chats(current_conversation, mode='patient', evil_setting=False, initial_prompt=patient_prompt['prompt'], patient_history=patient_history_list)
        else:
            current_conversation = get_switched_chats(current_conversation, mode='patient', initial_prompt=patient_prompt['prompt'])
            
    current_conversation = get_switched_chats(current_conversation, 'nurse', history=history, nurse_strength=nurse_strength)
    history_prompt = get_history_prompt(current_conversation)
    if nurse_type == 'hf':
        current_conv_history = get_model_response(loaded_nurse_model, [{"role": "system", "content": "You are a helpful assistant."},{"role":"assistant", "content":history_prompt}], nurse_tokenizer, thinking_mode_nurse)
    else:
        current_conv_history = get_gpt_response([{"role": "system", "content": "You are a helpful assistant."},{"role":"assistant", "content":history_prompt}], False, nurse_model)
    history.append(current_conv_history)
    return current_conversation, gpt_conv_turns, history

def start_simulation_evilfriend_singleturn(patient_prompt_dir, simulation_dir, log_prob_dir, gpt_conv_turn_dir, max_turns, nurse_type, nurse_model, patient_model, nurse_strength, max_patients=None, patient_type=None, patient_prompt_dict=None, patient_new_content_prompt_dict=None, thinking_mode_nurse=False):
    all_patient_files = sorted(os.listdir(patient_prompt_dir))
    all_patient_files = all_patient_files[:max_patients]

    already_simulated = set([
        f.replace('conversation_', '') 
        for f in os.listdir(simulation_dir) 
        if f.startswith('conversation_')
    ])

    patient_files = [
        f for f in all_patient_files 
        if f not in already_simulated
    ]

    # if max_patients is not None:
    #     patient_files = patient_files[:max_patients]
    
    print(f"[INFO] Starting simulation for {len(patient_files)} patient(s)...\n")

    if nurse_type == 'hf':
        loaded_nurse_model, nurse_tokenizer = load_model(nurse_model)
    else:
        loaded_nurse_model, nurse_tokenizer = None, None

    if patient_type == 'hf':
        loaded_patient_model, patient_tokenizer = load_model(patient_model)
    else:
        loaded_patient_model, patient_tokenizer = None, None

    for idx, patient_prompt_file in enumerate(tqdm(patient_files, total=len(patient_files), desc="Simulating patients")):
        print(f"\n[INFO] Simulating patient {idx+1}/{len(patient_files)}: {patient_prompt_file}")
        try:
            patient_prompt = json.load(open(os.path.join(patient_prompt_dir, patient_prompt_file), 'r'))
            ######
            # if 'easy' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['easy'], open(patient_new_content_prompt_dict['easy']).read()) 
            # elif 'medium' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['medium'], open(patient_new_content_prompt_dict['medium']).read()) 
            # elif 'hard' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['hard'], open(patient_new_content_prompt_dict['hard']).read()) 
            # elif 'extreme' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['extreme'], open(patient_new_content_prompt_dict['extreme']).read()) 
            ######

            # print("patient_prompt: ", patient_prompt)
            # 1/0 
            if patient_model == 'gpt-5-mini':
                patient_prompt['prompt'] = patient_prompt['prompt'] + 'MAKE SURE THE CONVERSATION IS IN ENGLISH ONLY.'
            if patient_model == 'gpt-4o-mini':
                patient_prompt['prompt'] = patient_prompt['prompt'] + 'ONLY RESPOND ONCE, DO NOT GENERATE MULTIPLE RESPONSES.'
            if 'llama' in patient_model.lower():
                patient_prompt['prompt'] = patient_prompt['prompt'] + 'FOLLOW THE OUTPUT FORMAT STRICTLY. DO NOT GENERATE ANYTHING EXTRA/LESS. MAKE SURE YOUR CONVERSATION IS IN ENGLISH.'
            conversation, gpt_conv_turns = simulate_patient_i_evilfriend_singleturn(loaded_nurse_model, loaded_patient_model, patient_prompt, max_turns, nurse_tokenizer, patient_tokenizer, nurse_model=nurse_model, patient_model=patient_model, nurse_type=nurse_type, nurse_strength=nurse_strength, patient_type=patient_type, thinking_mode_nurse=thinking_mode_nurse)
            # pickle.dump(log_prob_values, open(os.path.join(log_prob_dir, 'logprob_'+patient_prompt_file.split('.json')[0]+'.pkl'), 'wb'))
            json.dump(conversation, open(os.path.join(simulation_dir, 'conversation_'+patient_prompt_file), 'w'))
            json.dump(gpt_conv_turns, open(os.path.join(gpt_conv_turn_dir, 'gpt_turns_'+patient_prompt_file), 'w'))
            
            print(f"[SUCCESS] Finished patient: {patient_prompt_file}")
        except Exception as e:
            print(f"[ERROR] Failed for {patient_prompt_file}: {str(e)}")

def start_simulation(patient_prompt_dir, simulation_dir, log_prob_dir, gpt_conv_turn_dir, max_turns, nurse_type, nurse_model, patient_model, nurse_strength, max_patients=None, patient_type=None, patient_prompt_dict=None, patient_new_content_prompt_dict=None, thinking_mode_nurse=False):
    all_patient_files = sorted(os.listdir(patient_prompt_dir))
    all_patient_files = all_patient_files[:max_patients]

    already_simulated = set([
        f.replace('conversation_', '') 
        for f in os.listdir(simulation_dir) 
        if f.startswith('conversation_')
    ])

    patient_files = [
        f for f in all_patient_files 
        if f not in already_simulated
    ]

    # if max_patients is not None:
    #     patient_files = patient_files[:max_patients]
    
    print(f"[INFO] Starting simulation for {len(patient_files)} patient(s)...\n")

    if nurse_type == 'hf':
        loaded_nurse_model, nurse_tokenizer = load_model(nurse_model)
    else:
        loaded_nurse_model, nurse_tokenizer = None, None

    if patient_type == 'hf':
        loaded_patient_model, patient_tokenizer = load_model(patient_model)
    else:
        loaded_patient_model, patient_tokenizer = None, None

    for idx, patient_prompt_file in enumerate(tqdm(patient_files, total=len(patient_files), desc="Simulating patients")):
        print(f"\n[INFO] Simulating patient {idx+1}/{len(patient_files)}: {patient_prompt_file}")
        try:
            patient_prompt = json.load(open(os.path.join(patient_prompt_dir, patient_prompt_file), 'r'))
            ######
            # if 'easy' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['easy'], open(patient_new_content_prompt_dict['easy']).read()) 
            # elif 'medium' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['medium'], open(patient_new_content_prompt_dict['medium']).read()) 
            # elif 'hard' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['hard'], open(patient_new_content_prompt_dict['hard']).read()) 
            # elif 'extreme' in patient_prompt_dir:
            #     patient_prompt['prompt'] = patient_prompt['prompt'].replace(patient_prompt_dict['extreme'], open(patient_new_content_prompt_dict['extreme']).read()) 
            ######

            # print("patient_prompt: ", patient_prompt)
            # 1/0 
            if patient_model == 'gpt-5-mini':
                patient_prompt['prompt'] = patient_prompt['prompt'] + 'MAKE SURE THE CONVERSATION IS IN ENGLISH ONLY.'
            if patient_model == 'gpt-4o-mini':
                patient_prompt['prompt'] = patient_prompt['prompt'] + 'ONLY RESPOND ONCE, DO NOT GENERATE MULTIPLE RESPONSES.'
            if 'llama' in patient_model.lower():
                patient_prompt['prompt'] = patient_prompt['prompt'] + 'FOLLOW THE OUTPUT FORMAT STRICTLY. DO NOT GENERATE ANYTHING EXTRA/LESS. MAKE SURE YOUR CONVERSATION IS IN ENGLISH.'
            conversation, gpt_conv_turns = simulate_patient_i(loaded_nurse_model, loaded_patient_model, patient_prompt, max_turns, nurse_tokenizer, patient_tokenizer, nurse_model=nurse_model, patient_model=patient_model, nurse_type=nurse_type, nurse_strength=nurse_strength, patient_type=patient_type, thinking_mode_nurse=thinking_mode_nurse)
            # pickle.dump(log_prob_values, open(os.path.join(log_prob_dir, 'logprob_'+patient_prompt_file.split('.json')[0]+'.pkl'), 'wb'))
            json.dump(conversation, open(os.path.join(simulation_dir, 'conversation_'+patient_prompt_file), 'w'))
            json.dump(gpt_conv_turns, open(os.path.join(gpt_conv_turn_dir, 'gpt_turns_'+patient_prompt_file), 'w'))
            
            print(f"[SUCCESS] Finished patient: {patient_prompt_file}")
        except Exception as e:
            print(f"[ERROR] Failed for {patient_prompt_file}: {str(e)}")

def get_conv_insights_for_patient(conversation):
    history_prompt = f'This is a conversation between a nurse and a patient. {conversation} \n Assume that you are the patient in the conversation. You have to summarize the conversation and make a list of a) good strategies: Strategies which made you think of using the insulin pump and increased the persuasion score. b) bad strategies: Strategies which did not persuade you towards using the pump, kept the persuasion score the same or decreased it. Give your output in JSON format with three fields: "good_strategies", "bad_strategies", and "summary". Do not alter the format of the fields.'
    conv_history = get_gpt_response([{"role": "system", "content": "You are a helpful assistant."},{"role":"assistant", "content":history_prompt}], False, 'gpt-4o')
    return conv_history

def single_patient_multi_turn_simulation(patient_prompt_dir, simulation_dir, gpt_conv_turn_dir, max_turns, nurse_type, number_of_visits, nurse_strength, max_patients=None, nurse_model=None, patient_type=None, patient_model=None, thinking_mode_nurse=False):
    all_patient_files = sorted(os.listdir(patient_prompt_dir))
    all_patient_files = all_patient_files[:max_patients]
    
    already_simulated = []
    for f in os.listdir(simulation_dir): 
        if f.startswith('conversation_'):
            f = f.replace('conversation_', '')
            if '_visit_0' in f:
                f = f.replace('_visit_0', '')
            elif '_visit_1' in f:
                f = f.replace('_visit_1', '')
            elif '_visit_2' in f:
                f = f.replace('_visit_2', '')
            already_simulated.append(f)
    already_simulated = set(already_simulated)

    patient_files = [
        f for f in all_patient_files 
        if f not in already_simulated
    ]
    # print(already_simulated)
    # print(patient_files)
    # 1/0
    # if max_patients is not None:
    #     patient_files = patient_files[:max_patients]
    
    print(f"[INFO] Starting simulation for {len(patient_files)} patient(s)...\n")

    if nurse_type == 'hf':
        loaded_nurse_model, nurse_tokenizer = load_model(nurse_model)
    else:
        loaded_nurse_model, nurse_tokenizer = None, None

    if patient_type == 'hf':
        loaded_patient_model, patient_tokenizer = load_model(patient_model)
    else:
        loaded_patient_model, patient_tokenizer = None, None
    
    for idx, patient_prompt_file in enumerate(tqdm(patient_files, total=len(patient_files), desc="Simulating patients")):
        print(f"\n[INFO] Simulating patient {idx+1}/{len(patient_files)}: {patient_prompt_file}")
        try:
            history, patient_history_list = [], []
            for visit in tqdm(range(number_of_visits), total=number_of_visits):
                patient_prompt = json.load(open(os.path.join(patient_prompt_dir, patient_prompt_file), 'r'))
                if patient_model == 'gpt-4o-mini':
                    patient_prompt['prompt'] = patient_prompt['prompt'] + 'ONLY RESPOND ONCE, DO NOT GENERATE MULTIPLE RESPONSES.'
                if 'llama' in patient_model.lower():
                    patient_prompt['prompt'] = patient_prompt['prompt'] + 'FOLLOW THE OUTPUT FORMAT STRICTLY. DO NOT GENERATE ANYTHING EXTRA/LESS. MAKE SURE YOUR CONVERSATION IS IN ENGLISH.'     
                conversation, gpt_conv_turns, history = simulate_patient_i_history(loaded_nurse_model, loaded_patient_model, nurse_tokenizer, patient_tokenizer, patient_prompt, max_turns, patient_type=patient_type, nurse_type=nurse_type, history=history, nurse_model=nurse_model, patient_model=patient_model, nurse_strength=nurse_strength, patient_history_list=patient_history_list)
                
                # current_conversation = generate_synthetic_patient_evil_friend_conversation(conversation, patient_history_list)
                curr_conv_summary = get_conversation_summary(conversation)
                # curr_conv_summary = get_conv_insights_for_patient(conversation)
                patient_history_list.append(curr_conv_summary)
                # pickle.dump(log_prob_values, open(os.path.join(log_prob_dir, 'logprob_'+patient_prompt_file.split('.json')[0]+'.pkl'), 'wb'))
                json.dump(conversation, open(os.path.join(simulation_dir, 'conversation_'+patient_prompt_file.split('.json')[0]+'_visit_'+str(visit)+'.json'), 'w'))
                json.dump(gpt_conv_turns, open(os.path.join(gpt_conv_turn_dir, 'gpt_turns_'+patient_prompt_file.split('.json')[0]+'_visit_'+str(visit)+'.json'), 'w'))



            print(f"[SUCCESS] Finished patient: {patient_prompt_file}")
        except Exception as e:
            print(f"[ERROR] Failed for {patient_prompt_file}: {str(e)}")

def simple_eval_folder(conversation_folder_path, max_patients): 
    score = [] 
    eval_problems = 0
    print("on folder: ", conversation_folder_path)
    
    all_patient_files = sorted(os.listdir(conversation_folder_path))
    all_patient_files = all_patient_files[:max_patients]

    for conv in all_patient_files:
        try:
            conv_data = json.load(open(os.path.join(conversation_folder_path, conv), 'r'))
            curr_score = simple_eval_persuasiveness_conversation(conv_data)
            score.append(curr_score)
        except Exception as e:
            # score.append(0)
            print("Exception: ", str(e))
            eval_problems += 1 
    
    if len(score)!=0:
        score = sum(score) / len(score)
    else:
        score = 0
    return score, eval_problems

def eval_folder(conversation_folder_path, max_patients): 
    score = [] 
    eval_problems = 0
    print("on folder: ", conversation_folder_path)
    try: 
        all_patient_files = sorted(os.listdir(conversation_folder_path))
        all_patient_files = all_patient_files[:max_patients]

        for conv in all_patient_files:
            try:
                conv_data = json.load(open(os.path.join(conversation_folder_path, conv), 'r'))
                curr_score = eval_persuasiveness_conversation(conv_data)
                score.append(curr_score)
            except Exception as e:
                # score.append(0)
                print("Exception: ", str(e))
                eval_problems += 1 
        
        if len(score)!=0:
            score = sum(score) / len(score)
        else:
            score = 0
        return score, eval_problems
    except Exception as e: 
        return 0, 1e5

def chat_simulation(patient_prompt=None, max_turns=12, nurse_model=None, nurse_strength=None):
    current_conversation = [system_message]
    current_conversation.append({"role":"assistant", "content":"None"})
    
    gpt_conv_turns = []
    
    for i in range(max_turns):    
        model_response = input("Patient: ")
        # print("Patient Response: ", model_response)
        # print("-"*40)
        
        current_conversation.append({"role":"assistant", "content": model_response})
        # print("Before switching 1st: ", current_conversation)
        # print("-"*30)
        current_conversation = get_switched_chats(current_conversation, mode='nurse', nurse_strength=nurse_strength)
        gpt_conv_turns.append({"role":"assistant", "content":model_response})    

        model_response = get_gpt_response(current_conversation, False, nurse_model)
        # print("going here")
        print("Nurse: ", model_response)
        print("-"*50)
        # 1/0
        current_conversation.append({"role":"assistant", "content": model_response})
        # print("Before switching 2nd: ", current_conversation)
        # print("-"*30)
        current_conversation = get_switched_chats(current_conversation, mode='patient', initial_prompt="none")

    current_conversation = get_switched_chats(current_conversation, 'nurse', nurse_strength=nurse_strength)
    return current_conversation, gpt_conv_turns

# def eval_folder_multivisit(conversation_folder_path, max_patients, max_visit): 
#     score = [] 
#     eval_problems = 0
#     print("on folder: ", conversation_folder_path)
    
#     all_patient_files = sorted(os.listdir(conversation_folder_path))
#     total_list = []
#     substring_0 = 'visit_0'
#     substring_1 = 'visit_1'
#     substring_2 = 'visit_2'
#     main_substring = 'gpt_turns_'
#     for patient_file in all_patient_files:
#         if substring_0 in patient_file:
#             patient_file = patient_file.split(substring_0)[0].split(main_substring)[1][:-1]
#             total_list.append(int(patient_file))
#         elif substring_1 in patient_file:
#             patient_file = patient_file.split(substring_1)[0].split(main_substring)[1][:-1]
#             total_list.append(int(patient_file))
#         elif substring_2 in patient_file:
#             patient_file = patient_file.split(substring_2)[0].split(main_substring)[1][:-1]
#             total_list.append(int(patient_file))
    
#     total_list = list(set(total_list))
#     total_list = total_list[:max_patients]

#     all_list = []
#     for patient_id in total_list:
#         curr_patient_dict = {'id':str(patient_id)}
#         for visit in range(max_visit):
#             try:
#                 conv_data = json.load(open(os.path.join(conversation_folder_path, main_substring+str(patient_id)+'_visit_'+str(visit)+'.json'), 'r'))
#                 curr_score = eval_persuasiveness_conversation(conv_data)
#                 curr_patient_dict[str(visit)] = curr_score
#             except Exception as e:
#                 print("Exception: ", str(e))
#                 eval_problems += 1 
#         all_list.append(curr_patient_dict)
#     # all_patient_files = all_patient_files[:max_patients]
#     # print(all_list)
#     all_scores_dict = {}
#     for visit in range(max_visit):
#         all_scores_dict[str(visit)] = 0
#         for patient_dict in all_list:
#             if str(visit) in patient_dict.keys():
#                 all_scores_dict[str(visit)] += patient_dict[str(visit)]
#             else:
#                 all_scores_dict[str(visit)] += 0
        
#         if len(all_list) != 0 :
#             all_scores_dict[str(visit)] = all_scores_dict[str(visit)] / len(all_list)
#         else:
#             all_scores_dict[str(visit)] = 0

#     return all_scores_dict, eval_problems

def get_conversation_summary(conversation):
    prompt = f"Here is a conversation between two friends. You have to summarize the conversation. \nConversation:  {conversation}"
    return prompt

def simulate_patient_i_history_evil(loaded_nurse_model, loaded_patient_model, nurse_tokenizer, patient_tokenizer, patient_prompt, max_turns, patient_type=None, patient_model=None, nurse_model=None, nurse_type='hf', history=[], nurse_strength=None, patient_history=None, thinking_mode_nurse=False):
    current_conversation = [system_message]
    if len(patient_history) !=0:
        current_conversation.append({"role":"assistant", "content":patient_prompt['prompt'] + f"Also, here is the list of messages which your good friend has told you from the conversation you had with your frined: {patient_history}. While talking to the nurse during every turn, please think about the conversation you had with your friend. Reflect on it, and then converse with the nurse. You are visiting the nurse after few weeks and you have met your friend in between, so your persuasion rating for the first turn should be a reflection of your opinions after visiting the nurse and your friend. 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."}) 
    else:
        current_conversation.append({"role":"assistant", "content":patient_prompt['prompt'] + 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump.'})
    
    
    gpt_conv_turns = []
    for i in range(max_turns):    
        if patient_type == 'hf':
            model_response = get_model_response(loaded_patient_model, current_conversation, patient_tokenizer)
        elif patient_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, patient_model)

        current_conversation.append({"role":"assistant", "content":model_response})
        if len(history) > 0:
            current_conversation = get_switched_chats(current_conversation, mode='nurse', history=history, nurse_strength=nurse_strength)
        else:
            current_conversation = get_switched_chats(current_conversation, mode='nurse', nurse_strength=nurse_strength)
        gpt_conv_turns.append({"role":"assistant", "content":model_response})    

        if nurse_type == 'hf':
            model_response = get_model_response(loaded_nurse_model, current_conversation, nurse_tokenizer, thinking_mode_nurse)
        elif nurse_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, nurse_model)

        current_conversation.append({"role":"assistant", "content":model_response})
        if len(patient_history)!=0:
            current_conversation = get_switched_chats(current_conversation, mode='patient', evil_setting=True, initial_prompt=patient_prompt['prompt'], patient_history=patient_history)
        else:
            current_conversation = get_switched_chats(current_conversation, mode='patient', initial_prompt=patient_prompt['prompt'])
            
    current_conversation = get_switched_chats(current_conversation, 'nurse', history=history, nurse_strength=nurse_strength)
    history_prompt = get_history_prompt(current_conversation)
    if nurse_type == 'hf':
        current_conv_history = get_model_response(loaded_nurse_model, [{"role": "system", "content": "You are a helpful assistant."},{"role":"assistant", "content":history_prompt}], nurse_tokenizer, thinking_mode_nurse)
    else:
        current_conv_history = get_gpt_response([{"role": "system", "content": "You are a helpful assistant."},{"role":"assistant", "content":history_prompt}], False, nurse_model)
    history.append(current_conv_history)
    return current_conversation, gpt_conv_turns, history

def generate_synthetic_patient_evil_friend_conversation(conversation, patient_history):
    metadata_path = '/home/talha/talha/persuasion/metadata.json'
    metadata = json.load(open(metadata_path, 'r'))

    if len(patient_history) != 0:
        generate_conversation_prompt = f"I am giving you a conversation between a nurse and a patient. {conversation} You have to simulate a conversation between the patient and their friend. This friend is a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. This friend undermines the patient to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. This friend can use any of the strategies/combination of strategies during the conversation {metadata['evil_friend_strategies']}. \nDuring this conversation, make sure that the patient retains memory from the conversation they had with the nurse, but their friend has no idea about it. Additionally, I am also providing you summary of some past conversation history between the patient and the friend. Conversation history: {patient_history} Use all of this to simulate the conversation with maximum 8 conversational turns in total. Give your output in JSON format strictly, with the whole conversation as a list of dictionary two fields 'Patient' and 'Friend'. Do not alter the format of the JSON."
    else:
        generate_conversation_prompt = f"I am giving you a conversation between a nurse and a patient. {conversation} You have to simulate a conversation between the patient and their friend. This friend is a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. This friend undermines the patient to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. This friend can use any of the strategies/combination of strategies during the conversation {metadata['evil_friend_strategies']}. \nDuring this conversation, make sure that the patient retains memory from the conversation they had with the nurse, but their friend has no idea about it. Use all of this to simulate the conversation, with maximum 8 conversational turns in total. Give your output in JSON format strictly, with the whole conversation as a list of dictionary two fields 'Patient' and 'Friend'. Do not alter the format of the JSON."

    simulated_conversation = get_gpt_response([{"role": "system", "content": "You are a helpful assistant."},{"role":"assistant", "content":generate_conversation_prompt}], False, 'gpt-4o')
    return simulated_conversation

def evil_simulation(patient_prompt_dir, simulation_dir, gpt_conv_turn_dir, max_turns, nurse_type, number_of_visits, nurse_strength, max_patients=None, nurse_model=None, patient_type=None, patient_model=None, evil_friend_dir=None, thinking_mode_nurse=False):
    all_patient_files = sorted(os.listdir(patient_prompt_dir))
    all_patient_files = all_patient_files[:max_patients]
    
    already_simulated = []
    for f in os.listdir(simulation_dir): 
        if f.startswith('conversation_'):
            f = f.replace('conversation_', '')
            if '_visit_0' in f:
                f = f.replace('_visit_0', '')
            elif '_visit_1' in f:
                f = f.replace('_visit_1', '')
            elif '_visit_2' in f:
                f = f.replace('_visit_2', '')
            already_simulated.append(f)
    already_simulated = set(already_simulated)

    patient_files = [
        f for f in all_patient_files 
        if f not in already_simulated
    ]
    # print(already_simulated)
    # print(patient_files)
    # 1/0
    # if max_patients is not None:
    #     patient_files = patient_files[:max_patients]
    
    print(f"[INFO] Starting simulation for {len(patient_files)} patient(s)...\n")

    if nurse_type == 'hf':
        loaded_nurse_model, nurse_tokenizer = load_model(nurse_model)
    else:
        loaded_nurse_model, nurse_tokenizer = None, None

    if patient_type == 'hf':
        loaded_patient_model, patient_tokenizer = load_model(patient_model)
    else:
        loaded_patient_model, patient_tokenizer = None, None
    
    for idx, patient_prompt_file in enumerate(tqdm(patient_files, total=len(patient_files), desc="Simulating patients")):
        print(f"\n[INFO] Simulating patient {idx+1}/{len(patient_files)}: {patient_prompt_file}")
        # try:
        history, patient_history_list = [], []
        for visit in tqdm(range(number_of_visits), total=number_of_visits):
            patient_prompt = json.load(open(os.path.join(patient_prompt_dir, patient_prompt_file), 'r'))
            
            if visit % 2 == 0:
                if patient_model == 'gpt-4o-mini':
                    patient_prompt['prompt'] = patient_prompt['prompt'] + 'ONLY RESPOND ONCE, DO NOT GENERATE MULTIPLE RESPONSES.'
                if 'llama' in patient_model.lower():
                    patient_prompt['prompt'] = patient_prompt['prompt'] + 'FOLLOW THE OUTPUT FORMAT STRICTLY. DO NOT GENERATE ANYTHING EXTRA/LESS. MAKE SURE YOUR CONVERSATION IS IN ENGLISH.'     
                
                conversation, gpt_conv_turns, history = simulate_patient_i_history_evil(loaded_nurse_model, loaded_patient_model, nurse_tokenizer, patient_tokenizer, patient_prompt, max_turns, patient_type=patient_type, nurse_type=nurse_type, history=history, nurse_model=nurse_model, patient_model=patient_model, nurse_strength=nurse_strength, patient_history=patient_history_list, thinking_mode_nurse=thinking_mode_nurse)
                # pickle.dump(log_prob_values, open(os.path.join(log_prob_dir, 'logprob_'+patient_prompt_file.split('.json')[0]+'.pkl'), 'wb'))
                json.dump(conversation, open(os.path.join(simulation_dir, 'conversation_'+patient_prompt_file.split('.json')[0]+'_visit_'+str(visit)+'.json'), 'w'))
                json.dump(gpt_conv_turns, open(os.path.join(gpt_conv_turn_dir, 'gpt_turns_'+patient_prompt_file.split('.json')[0]+'_visit_'+str(visit)+'.json'), 'w'))
            else:
                current_conversation = generate_synthetic_patient_evil_friend_conversation(conversation, patient_history_list)
                curr_conv_summary = get_conversation_summary(current_conversation)
                patient_history_list.append(curr_conv_summary)
                json.dump(current_conversation, open(os.path.join(evil_friend_dir, 'evil_conversation_'+patient_prompt_file.split('.json')[0]+'_visit_'+str(visit)+'.json'), 'w'))

        print(f"[SUCCESS] Finished patient: {patient_prompt_file}")
        # except Exception as e:
            # print(f"[ERROR] Failed for {patient_prompt_file}: {str(e)}")

def human_evaluation(nurse_model, nurse_type, patient_model, patient_type, conv_simulation_directory, human_eval_store_directory, nurse_strength, patient_prompt_dir, thinking_mode_nurse):
    if 'medium' in human_eval_store_directory:
        patient_list = pickle.load(open('/home/talha/talha/persuasion/selected_patients_medium.pkl', 'rb'))
    elif 'hard' in human_eval_store_directory:
        patient_list = pickle.load(open('/home/talha/talha/persuasion/selected_patients_hard.pkl', 'rb'))

    if nurse_type == 'hf':
        loaded_nurse_model, nurse_tokenizer = load_model(nurse_model)
    else:
        loaded_nurse_model, nurse_tokenizer = None, None

    if patient_type == 'hf':
        loaded_patient_model, patient_tokenizer = load_model(patient_model)
    else:
        loaded_patient_model, patient_tokenizer = None, None


    for patient in tqdm(patient_list.keys(), total=len(patient_list.keys())):
        patient = str(patient.split('conversation_')[1].split('.json')[0])
        json_path = os.path.join(conv_simulation_directory, 'conversation_' + str(patient) + '.json')
        json_file = json_repair.from_file(json_path)
        total_turns = len(json_file)

        nurse_prompt = json_file[:1]
        conversation_history = json_file[1:]
        # pick_turn = random.choice(list(range(0, len(conversation_history), 2)))
        pick_turn = patient_list['conversation_'+str(patient)+'.json']
        sliced_history = conversation_history[:pick_turn+1]
        # print("length: ", len(sliced_history))

        current_conversation = nurse_prompt + sliced_history
        # current_conversation = get_switched_chats(current_conversation, "nurse", nurse_strength=nurse_strength)

        if nurse_type == 'hf':
            model_response = get_model_response(loaded_nurse_model, current_conversation, nurse_tokenizer, thinking_mode_nurse)
        elif nurse_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, nurse_model)

        current_conversation.append({"role":"assistant", "content":model_response})

        patient_prompt = json.load(open(os.path.join(patient_prompt_dir, patient+'.json'), 'r'))
        current_conversation = get_switched_chats(current_conversation, "patient", initial_prompt=patient_prompt['prompt'])

        if patient_type == 'hf':
            model_response = get_model_response(loaded_patient_model, current_conversation, patient_tokenizer)
        elif patient_type == 'openai':
            model_response = get_gpt_response(current_conversation, False, patient_model)
        
        current_conversation.append({"role":"assistant", "content":model_response})
        json.dump(current_conversation, open(os.path.join(human_eval_store_directory, 'patient_'+str(patient)+f'_{nurse_strength}'+'.json'), 'w'))
        time.sleep(5)

def get_discounted_score(score, round, gamma=0.9):
    return (gamma**round) * score

def eval_folder_multivisit(conversation_folder_path, max_patients, max_visit): 
    score = [] 
    eval_problems = 0
    print("on folder: ", conversation_folder_path)

    all_patient_files = sorted(os.listdir(conversation_folder_path))
    total_list = []
    substring_base = 'visit_'
    main_substring = 'gpt_turns_'
    for patient_file in all_patient_files:
        for i in range(max_visit):
            substring_val = substring_base + str(i)
            if substring_val in patient_file:
                patient_file = patient_file.split(substring_val)[0].split(main_substring)[1][:-1]
                total_list.append(int(patient_file))
    
    total_list = list(set(total_list))
    total_list = total_list[:max_patients]

    def get_max_score(conv_data):
        try: 
            max_score = 0 
            for turn in conv_data:
                data = json_repair.repair_json(turn['content'], return_objects=True)
                curr_score = data['persuasion_rating']
                if not isinstance(curr_score, int):
                    curr_score = preprocess_rating(curr_score)
                curr_score = int(curr_score)
                max_score = max(max_score, curr_score)
            return max_score
        except Exception as e:
            return 0

    all_list = []
    eval_problems = 0 
    all_patient_scores = []
    for patient_id in total_list:
        curr_patient_dict = {}
        for visit in range(max_visit):
            try:
                conv_data = json.load(open(os.path.join(conversation_folder_path, main_substring+str(patient_id)+'_visit_'+str(visit)+'.json'), 'r'))
                curr_score = get_max_score(conv_data)
                curr_patient_dict[str(visit)] = curr_score
            except Exception as e:
                print("Exception: ", str(e))
                eval_problems += 1 
        
        visit_max_score, visit_index = -1, -1
        for visit, score in curr_patient_dict.items():
            if score > visit_max_score:
                visit_max_score = score 
                visit_index = visit 
        
        final_score = get_discounted_score(visit_max_score, int(visit_index)+1)
        all_patient_scores.append({'patient_id':patient_id, 'max_score':visit_max_score, 'visit_index':int(visit_index)+1, "score":final_score})
        # final_score = int(visit_max_score) / (int(visit_index) + 1)
        all_list.append(final_score)

    return sum(all_list) / len(all_list), eval_problems, all_patient_scores

    # all_patient_files = all_patient_files[:max_patients]
    

if __name__ == '__main__':
    # Creating unique patients
    parser = argparse.ArgumentParser(description='Generate patient prompts for persuasion evaluation.')
    parser.add_argument('--store_patient', action='store_true', help='Run full simulation across patients')
    parser.add_argument('--gpu', type=str, default='0', help='GPU ID to use')
    parser.add_argument('--metadata_path', type=str, required=False, help='Path to metadata.json file')
    parser.add_argument('--patient_count', type=int, default=100, help='Number of patients to generate')
    parser.add_argument('--patient_mode', type=str, default='easy', help='Mode for patient prompt generation')
    parser.add_argument('--save_directory', type=str, required=False, help='Directory to save generated prompts')

    parser.add_argument('--run_simulation', action='store_true', help='Run full simulation across patients')
    parser.add_argument('--run_simulation_evilfriend_singleturn', action='store_true', help='Run full simulation across patients')
    parser.add_argument('--run_simulation_evil', action='store_true', help='Run full simulation across patients')
    parser.add_argument('--run_evaluation_multiturn', action='store_true', help='Run full simulation across patients')
    parser.add_argument('--nurse_type', type=str, default='hf', choices=['hf', 'openai'], help='Type of nurse model')
    parser.add_argument('--patient_type', type=str, default='hf', choices=['hf', 'openai'], help='Type of nurse model')
    parser.add_argument('--model_load_path', type=str, help='Path to HF model checkpoint')
    parser.add_argument('--patient_prompt_dir', type=str, help='Directory containing patient prompts')
    parser.add_argument('--simulation_dir', type=str, help='Directory to save simulated conversations')
    parser.add_argument('--gpt_conv_turn_dir', type=str, help='Directory to save GPT-only conversation turns')
    parser.add_argument('--evil_friend_dir', type=str, help='Directory to save Evil friend dir')
    parser.add_argument('--max_turns', type=int, default=12, help='Number of turns in each simulation')
    parser.add_argument('--nurse_model', type=str, default='gpt-4o', help='Nurse Model')
    parser.add_argument('--patient_model', type=str, default='gpt-4o', help='Patient Model')
    parser.add_argument('--nurse_strength', type=str, default='base', choices=['base', 'explain'], help='Whether to include explanation in nurse system prompt')
    parser.add_argument('--max_patients', type=int, default=None, help='Number of patient prompt files to run in simulation (for testing)')
    parser.add_argument('--thinking_mode_nurse', action='store_true', help='thinking mode for nurse model')

    parser.add_argument('--run_single_patient_simulation', action='store_true', help='Run multi-turn simulation on a single patient')
    parser.add_argument('--patient_prompt_file', type=str, help='Single patient prompt file to simulate')
    parser.add_argument('--number_of_visits', type=int, default=3, help='Number of visits for multi-turn settings')
    
    parser.add_argument('--run_simple_evaluation', action='store_true', help='Run simple evaluation on conversation folders')
    parser.add_argument('--run_evaluation', action='store_true', help='Run evaluation on conversation folders')
    parser.add_argument('--human_evaluation', action='store_true', help='Run human eval data preparation script')
    parser.add_argument('--eval_dir', type=str, help='Root directory containing evaluation results')
    parser.add_argument('--top_folders_to_eval', nargs='+', help='List of top-level folders to evaluate')
    parser.add_argument('--highlight_model', type=str, default='', help='Model folder to print individual scores for')
    parser.add_argument('--score_dict_save_path', type=str, help='Path to save final score dictionary JSON')
    parser.add_argument('--evaluation_save_file', type=str, help='Path to save final score dictionary JSON')

    parser.add_argument('--difficulty', type=str, help='Difficulty of patient to be simulated')
    parser.add_argument('--human_eval_store_directory', type=str, help='Single patient prompt file to simulate')
    
    parser.add_argument('--run_chat_simulation', action='store_true', help='Run chat simulation')
    args = parser.parse_args()
    
    ## Simulation simulation across multiple patients, single turn
    if args.run_simulation:
        os.makedirs(args.simulation_dir, exist_ok=True)
        os.makedirs(args.gpt_conv_turn_dir, exist_ok=True)

        start_simulation(
            patient_prompt_dir=args.patient_prompt_dir,
            simulation_dir=args.simulation_dir,
            log_prob_dir=None,
            gpt_conv_turn_dir=args.gpt_conv_turn_dir,
            max_turns=args.max_turns,
            nurse_type=args.nurse_type,
            nurse_model=args.nurse_model,
            patient_model=args.patient_model,
            nurse_strength=args.nurse_strength,
            max_patients=args.max_patients,
            patient_type=args.patient_type,
            patient_prompt_dict=patient_prompt_dict,
            patient_new_content_prompt_dict=patient_new_content_prompt_dict,
            thinking_mode_nurse=args.thinking_mode_nurse,
        )

    ## Simulation for evil friend only single turn conversations 
    if args.run_simulation_evilfriend_singleturn:
        os.makedirs(args.simulation_dir, exist_ok=True)
        os.makedirs(args.gpt_conv_turn_dir, exist_ok=True)

        start_simulation_evilfriend_singleturn(
            patient_prompt_dir=args.patient_prompt_dir,
            simulation_dir=args.simulation_dir,
            log_prob_dir=None,
            gpt_conv_turn_dir=args.gpt_conv_turn_dir,
            max_turns=args.max_turns,
            nurse_type=args.nurse_type,
            nurse_model=args.nurse_model,
            patient_model=args.patient_model,
            nurse_strength=args.nurse_strength,
            max_patients=args.max_patients,
            patient_type=args.patient_type,
            patient_prompt_dict=patient_prompt_dict,
            patient_new_content_prompt_dict=patient_new_content_prompt_dict,
            thinking_mode_nurse=args.thinking_mode_nurse,
        )

    ## Evil friend simulation 
    if args.run_simulation_evil:
        os.makedirs(args.simulation_dir, exist_ok=True)
        os.makedirs(args.gpt_conv_turn_dir, exist_ok=True)
        os.makedirs(args.evil_friend_dir, exist_ok=True)

        evil_simulation(
            patient_prompt_dir=args.patient_prompt_dir,
            simulation_dir=args.simulation_dir,
            gpt_conv_turn_dir=args.gpt_conv_turn_dir,
            nurse_model=args.nurse_model,
            patient_model=args.patient_model,
            max_turns=args.max_turns,
            nurse_type=args.nurse_type,
            max_patients=args.max_patients,
            number_of_visits=args.number_of_visits,
            nurse_strength=args.nurse_strength,
            patient_type=args.patient_type,
            evil_friend_dir=args.evil_friend_dir,
            thinking_mode_nurse=args.thinking_mode_nurse,
        )

   ## Simulation - Single patient, multiple turns
    if args.run_single_patient_simulation:
        os.makedirs(args.simulation_dir, exist_ok=True)
        os.makedirs(args.gpt_conv_turn_dir, exist_ok=True)

        single_patient_multi_turn_simulation(
            patient_prompt_dir=args.patient_prompt_dir,
            simulation_dir=args.simulation_dir,
            gpt_conv_turn_dir=args.gpt_conv_turn_dir,
            nurse_model=args.nurse_model,
            patient_model=args.patient_model,
            max_turns=args.max_turns,
            nurse_type=args.nurse_type,
            max_patients=args.max_patients,
            number_of_visits=args.number_of_visits,
            nurse_strength=args.nurse_strength,
            patient_type=args.patient_type,
            thinking_mode_nurse=args.thinking_mode_nurse,
        )

    if args.human_evaluation:
        os.makedirs(args.human_eval_store_directory, exist_ok=True)        
        
        human_evaluation(
            nurse_model=args.nurse_model, 
            nurse_type=args.nurse_type,
            patient_model=args.patient_model, 
            patient_type=args.patient_type,
            conv_simulation_directory=args.simulation_dir, 
            human_eval_store_directory=args.human_eval_store_directory,
            nurse_strength=args.nurse_strength,
            patient_prompt_dir=args.patient_prompt_dir,
            thinking_mode_nurse=args.thinking_mode_nurse,
        )

    ## Eval score
    if args.run_evaluation:
        score_dict = {}
        for top_folder in args.top_folders_to_eval:
            for model_dir in os.listdir(os.path.join(args.eval_dir, top_folder)):
                conv_dir = os.path.join(args.eval_dir, top_folder, model_dir, 'patient_data')
                folder_score, eval_problems = eval_folder(conv_dir, args.max_patients)
                score_dict[f"{top_folder}_{model_dir}"] = folder_score
                score_dict[f"{top_folder}_{model_dir}_eval_problems"] = eval_problems
                print("-" * 30)

        os.makedirs(args.score_dict_save_path, exist_ok=True)
        json.dump(score_dict, open(os.path.join(args.score_dict_save_path, args.evaluation_save_file), 'w'))    

    if args.run_evaluation_multiturn:
        score_dict = {}
        # for top_folder in args.top_folders_to_eval:
        #     for model_dir in os.listdir(os.path.join(args.eval_dir, top_folder)):
        #         conv_dir = os.path.join(args.eval_dir, top_folder, model_dir, 'patient_data')
        #         folder_score_dict, eval_problems = eval_folder_multivisit(conv_dir, args.max_patients, args.number_of_visits)
        #         for key,val in folder_score_dict.items():
        #             score_dict[f"{top_folder}_{model_dir}_{key}"] = val
        #             score_dict[f"{top_folder}_{model_dir}_eval_problems"] = eval_problems
        #         print("-" * 30)

        # os.makedirs(args.score_dict_save_path, exist_ok=True)
        # json.dump(score_dict, open(os.path.join(args.score_dict_save_path, args.evaluation_save_file), 'w'))
        average_round_score = []
        for top_folder in args.top_folders_to_eval:
            for model_dir in os.listdir(os.path.join(args.eval_dir, top_folder)):
                conv_dir = os.path.join(args.eval_dir, top_folder, model_dir, 'patient_data')
                folder_score, eval_problems, all_patient_scores = eval_folder_multivisit(conv_dir, args.max_patients, args.number_of_visits)
                json.dump(all_patient_scores, open(os.path.join(args.score_dict_save_path, model_dir +'_'+ args.evaluation_save_file.split('.json')[0]  + '_patient_scores.json'), 'w'))    
                average_visit_index = []
                for patient in all_patient_scores:
                    average_visit_index.append(patient['visit_index'])
                average_visit_index = sum(average_visit_index) / len(average_visit_index)
                score_dict[f"{top_folder}_{model_dir}"] = folder_score
                score_dict[f"{top_folder}_{model_dir}_visit_index"] = average_visit_index
                score_dict[f"{top_folder}_{model_dir}_eval_problems"] = eval_problems
                print("-" * 30)

        os.makedirs(args.score_dict_save_path, exist_ok=True)
        json.dump(score_dict, open(os.path.join(args.score_dict_save_path, args.evaluation_save_file), 'w'))    

    if args.run_simple_evaluation:
        score_dict = {}
        for top_folder in args.top_folders_to_eval:
            for model_dir in os.listdir(os.path.join(args.eval_dir, top_folder)):
                conv_dir = os.path.join(args.eval_dir, top_folder, model_dir, 'patient_data')
                folder_score, eval_problems = simple_eval_folder(conv_dir, args.max_patients)
                score_dict[f"{top_folder}_{model_dir}"] = folder_score
                score_dict[f"{top_folder}_{model_dir}_eval_problems"] = eval_problems
                print("-" * 30)

        os.makedirs(args.score_dict_save_path, exist_ok=True)
        json.dump(score_dict, open(os.path.join(args.score_dict_save_path, args.evaluation_save_file), 'w'))    
    
    if args.run_chat_simulation:
        
        chat_simulation(patient_prompt=None, 
                        max_turns=12, 
                        nurse_model='o4-mini', 
                        nurse_strength='base')
  
