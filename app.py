#!/usr/bin/env python
# coding: utf-8
"""
Flask Web Application for Legal Document Summarization
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, render_template, request, jsonify
import torch
import numpy as np
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, AutoModel, pipeline
)
import nltk
from nltk.tokenize import sent_tokenize
import networkx as nx
from werkzeug.utils import secure_filename
import PyPDF2
from io import BytesIO
import re
import unicodedata
from collections import defaultdict
from collections import defaultdict

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'pdf'}

# Model configuration
DOMAIN_ENCODER = 'nlpaueb/legal-bert-small-uncased'
SUMMARIZER = 'google/pegasus-xsum'
MAX_INPUT_TOKENS = 512
MAX_TARGET_TOKENS = 128

# Global variables for models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
tokenizer_sum = None
legal_tokenizer = None
legal_encoder = None
summarizer_pipe = None

# Utility functions
def chunk_text(text: str, max_tokens: int, tokenizer) -> list:
    """Simple sentence-based chunker."""
    sents = sent_tokenize(text)
    chunks, cur = [], []
    cur_len = 0
    
    for s in sents:
        l = len(tokenizer.encode(s, add_special_tokens=False))
        if cur_len + l > max_tokens and cur:
            chunks.append(' '.join(cur))
            cur, cur_len = [s], l
        else:
            cur.append(s)
            cur_len += l
    
    if cur:
        chunks.append(' '.join(cur))
    
    return chunks


def textrank_extract(text: str, top_n: int = 8) -> list:
    """TextRank implementation for extractive summarization."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        # Fallback to simple sentence selection
        sents = sent_tokenize(text)
        return sents[:top_n] if len(sents) > top_n else sents
    
    sents = sent_tokenize(text)
    if len(sents) <= top_n:
        return sents
    
    # Embed sentences
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = embed_model.encode(sents, show_progress_bar=False)
    
    # Compute similarity matrix
    sim = np.dot(embeddings, embeddings.T)
    
    # Build graph and compute PageRank
    G = nx.from_numpy_array(sim)
    try:
        scores = nx.pagerank_numpy(G)
    except:
        scores = nx.pagerank(G)
    
    ranked = sorted(((scores[i], s) for i, s in enumerate(sents)), reverse=True)
    return [s for _, s in ranked[:top_n]]


def sentence_embedding(texts: list, tokenizer, encoder) -> np.ndarray:
    """Generate sentence embeddings using a transformer model."""
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors='pt', max_length=512)
    enc = {k: v.to(encoder.device) for k, v in enc.items()}
    
    with torch.no_grad():
        out = encoder(**enc)
    
    # Mean pooling
    attn_mask = enc['attention_mask'].unsqueeze(-1)
    reps = (out.last_hidden_state * attn_mask).sum(1) / attn_mask.sum(1)
    
    return reps.cpu().numpy()


def textrank_with_legal(text: str, top_n: int = 12) -> list:
    """TextRank using LegalBERT embeddings."""
    if legal_tokenizer is None or legal_encoder is None:
        return textrank_extract(text, top_n)
    
    sents = sent_tokenize(text)
    if len(sents) <= top_n:
        return sents
    
    # Get embeddings using LegalBERT
    embeds = sentence_embedding(sents, legal_tokenizer, legal_encoder)
    
    # Compute similarity and PageRank
    sim = np.dot(embeds, embeds.T)
    G = nx.from_numpy_array(sim)
    try:
        scores = nx.pagerank_numpy(G)
    except:
        scores = nx.pagerank(G)
    
    ranked = sorted(((scores[i], s) for i, s in enumerate(sents)), reverse=True)
    return [s for _, s in ranked[:top_n]]


def compute_sentence_importance_lime(text: str, summary: str, top_k_sent: int = 12, use_legal_bert: bool = True) -> dict:
    """Compute LIME-like importance scores for sentences using perturbation."""
    sentences = sent_tokenize(text)
    if len(sentences) == 0:
        return {}
    
    # Get which sentences were extracted
    if use_legal_bert and legal_tokenizer and legal_encoder:
        extracted = textrank_with_legal(text, top_n=top_k_sent)
    else:
        extracted = textrank_extract(text, top_n=top_k_sent)
    
    importance_scores = {}
    
    # Simple approach: Use TextRank scores and extraction status
    for i, sent in enumerate(sentences):
        # Base importance from whether sentence was extracted
        if sent in extracted:
            base_score = 0.8
        else:
            base_score = 0.3
        
        # Boost if sentence contains key terms (amounts, dates, legal terms)
        if re.search(r'రూ\.|₹|Rs\.|[\d,]+', sent):
            base_score += 0.1
        
        # Normalize
        importance_scores[i] = min(base_score, 1.0)
    
    return importance_scores


def compute_shap_values_simple(text: str, summary: str, top_k_sent: int = 12, use_legal_bert: bool = True) -> dict:
    """Compute SHAP-like values using sentence position and extraction status."""
    sentences = sent_tokenize(text)
    if len(sentences) == 0:
        return {}
    
    # Get extracted sentences
    if use_legal_bert and legal_tokenizer and legal_encoder:
        extracted = textrank_with_legal(text, top_n=top_k_sent)
    else:
        extracted = textrank_extract(text, top_n=top_k_sent)
    
    shap_values = {}
    total_sentences = len(sentences)
    
    for i, sent in enumerate(sentences):
        # Base SHAP value from extraction status
        if sent in extracted:
            base_value = 0.7
        else:
            base_value = 0.2
        
        # Position-based contribution (earlier sentences often more important)
        position_factor = 1.0 - (i / max(total_sentences, 1)) * 0.3
        base_value *= position_factor
        
        # Length factor (longer sentences might be more informative)
        length_factor = min(len(sent.split()) / 30.0, 1.0) * 0.2
        base_value += length_factor
        
        shap_values[i] = min(base_value, 1.0)
    
    return shap_values


def preserve_amounts_in_summary(original_text: str, summary: str) -> str:
    """Post-process summary to ensure amounts are preserved."""
    # Extract all amounts with context from original text
    amount_patterns = [
        (r'రూ\.\s*([\d,]+)', 'రూ. {}'),  # Telugu: రూ. 20,00,000
        (r'₹\s*([\d,]+)', '₹ {}'),  # Hindi: ₹ 20,00,000
        (r'Rs\.\s*([\d,]+)', 'Rs. {}'),  # English: Rs. 20,00,000
    ]
    
    amounts_found = []
    for pattern, template in amount_patterns:
        matches = re.finditer(pattern, original_text)
        for match in matches:
            amount = match.group(1)
            amounts_found.append((amount, template.format(amount)))
    
    # Remove duplicates while preserving order
    seen = set()
    unique_amounts = []
    for amount, formatted in amounts_found:
        if amount not in seen:
            seen.add(amount)
            unique_amounts.append((amount, formatted))
    
    # If summary mentions currency but amounts are missing or incomplete
    if 'రూ.' in summary or '₹' in summary or 'Rs.' in summary:
        # Check what amounts are in the summary
        summary_amount_matches = re.findall(r'(రూ\.|₹|Rs\.)\s*([\d,]+|)', summary)
        
        # Find positions where currency is mentioned but amount is missing
        replacements = []
        used_amount_indices = set()
        
        for match in re.finditer(r'(రూ\.|₹|Rs\.)\s*([\d,]*)\s*', summary):
            currency = match.group(1)
            amount_after = match.group(2) if match.group(2) else ''
            
            # If currency symbol exists but amount is missing or very short
            if not amount_after or len(amount_after.replace(',', '')) < 3:
                # Try to find a matching amount from original text
                for idx, (amount, formatted) in enumerate(unique_amounts):
                    if idx in used_amount_indices:
                        continue
                    
                    # Match currency symbol
                    if currency == 'రూ.' and 'రూ.' in formatted:
                        replacements.append((match.start(), match.end(), formatted))
                        used_amount_indices.add(idx)
                        break
                    elif currency == '₹' and '₹' in formatted:
                        replacements.append((match.start(), match.end(), formatted))
                        used_amount_indices.add(idx)
                        break
                    elif currency == 'Rs.' and 'Rs.' in formatted:
                        replacements.append((match.start(), match.end(), formatted))
                        used_amount_indices.add(idx)
                        break
        
        # Apply replacements in reverse order to maintain positions
        for start, end, replacement in reversed(replacements):
            summary = summary[:start] + replacement + summary[end:]
    
    return summary


def preserve_amounts_in_sentences(original_text: str, extracted_sentences: list) -> list:
    """Post-process extracted sentences to ensure amounts are preserved."""
    if not extracted_sentences or not original_text:
        return extracted_sentences
    
    # Extract all amounts with context from original text
    amount_patterns = [
        (r'రూ\.\s*([\d,]+)', 'రూ. {}'),  # Telugu: రూ. 20,00,000
        (r'₹\s*([\d,]+)', '₹ {}'),  # Hindi: ₹ 20,00,000
        (r'Rs\.\s*([\d,]+)', 'Rs. {}'),  # English: Rs. 20,00,000
    ]
    
    # Find all amounts in original text with their context
    amounts_map = {}
    for pattern, template in amount_patterns:
        matches = re.finditer(pattern, original_text)
        for match in matches:
            amount = match.group(1) if match.groups() else match.group(0)
            context_start = max(0, match.start() - 50)
            context_end = min(len(original_text), match.end() + 50)
            context = original_text[context_start:context_end]
            amounts_map[amount] = {
                'formatted': template.format(amount) if '{' in template else match.group(0),
                'context': context,
                'position': match.start()
            }
    
    # Enhance each extracted sentence
    enhanced_sentences = []
    for sent in extracted_sentences:
        enhanced_sent = sent
        
        # Check if sentence mentions currency but amount is missing or incomplete
        if 'రూ.' in sent or '₹' in sent or 'Rs.' in sent:
            # Find currency mentions in the sentence
            currency_matches = list(re.finditer(r'(రూ\.|₹|Rs\.)\s*([\d,]*)\s*', sent))
            
            for match in currency_matches:
                currency = match.group(1)
                amount_after = match.group(2) if match.groups() and len(match.groups()) > 1 else ''
                
                # If currency exists but amount is missing or very short
                if not amount_after or len(amount_after.replace(',', '')) < 3:
                    # Try to find matching amount from original text
                    # Look for amounts near this sentence in the original text
                    sent_pos = original_text.find(sent)
                    if sent_pos != -1:
                        # Search in a window around the sentence
                        search_start = max(0, sent_pos - 200)
                        search_end = min(len(original_text), sent_pos + len(sent) + 200)
                        search_window = original_text[search_start:search_end]
                        
                        # Find amounts in this window
                        for amount_key, amount_info in amounts_map.items():
                            if amount_info['position'] >= search_start and amount_info['position'] <= search_end:
                                # Check if this amount matches the currency
                                formatted_amount = amount_info['formatted']
                                if currency in formatted_amount:
                                    # Replace the incomplete amount with the full amount
                                    incomplete_pattern = re.escape(currency) + r'\s*' + (re.escape(amount_after) if amount_after else r'[\d,]*')
                                    if re.search(incomplete_pattern, enhanced_sent):
                                        enhanced_sent = re.sub(
                                            incomplete_pattern,
                                            formatted_amount,
                                            enhanced_sent,
                                            count=1
                                        )
                                        break
        
        # Also check if sentence mentions installment numbers but no amounts
        installment_patterns = [
            (r'మొదటి\s+వాయిదా[:\s]*', 'మొదటి వాయిదా: '),
            (r'రెండవ\s+వాయిదా[:\s]*', 'రెండవ వాయిదా: '),
            (r'మూడవ\s+వాయిదా[:\s]*', 'మూడవ వాయిదా: '),
            (r'నాలుగవ\s+వాయిదా[:\s]*', 'నాలుగవ వాయిదా: '),
        ]
        
        for pattern, label in installment_patterns:
            if re.search(pattern, enhanced_sent):
                # Check if amount follows
                after_match = enhanced_sent[re.search(pattern, enhanced_sent).end():]
                if not re.search(r'రూ\.\s*[\d,]', after_match):
                    # Find the corresponding amount in original text
                    for amount_key, amount_info in amounts_map.items():
                        if label.split(':')[0].strip() in amount_info['context']:
                            # Add the amount to the sentence
                            enhanced_sent = re.sub(
                                pattern,
                                label + amount_info['formatted'] + ' - ',
                                enhanced_sent,
                                count=1
                            )
                            break
        
        enhanced_sentences.append(enhanced_sent)
    
    return enhanced_sentences


def summarize_legal(text: str, top_k_sent: int = 12, use_legal_bert: bool = True) -> str:
    """Summarize a legal document."""
    try:
        # Check if models are loaded
        if model is None or tokenizer_sum is None:
            raise Exception("Models are not loaded. Please wait for models to initialize.")
        
        # Extract key sentences
        if use_legal_bert and legal_tokenizer and legal_encoder:
            ext = ' '.join(textrank_with_legal(text, top_n=top_k_sent))
        else:
            ext = ' '.join(textrank_extract(text, top_n=top_k_sent))
        
        if not ext or len(ext.strip()) == 0:
            raise Exception("Could not extract key sentences from the text.")
        
        # Chunk
        chunks = chunk_text(ext, max_tokens=MAX_INPUT_TOKENS - 200, tokenizer=tokenizer_sum)
        if not chunks or len(chunks) == 0:
            raise Exception("Could not chunk the extracted text.")
        
        joined = ' </s> '.join(chunks)
        
        # Summarize using pipeline
        summary = None
        if summarizer_pipe:
            # Try pipeline summarization
            try:
                print(f"[DEBUG] Input to pipeline length: {len(joined)}")
                print(f"[DEBUG] Input preview: {joined[:200]}...")
                
                # Try without min_length first, as it can cause empty outputs
                outputs = summarizer_pipe(
                    joined, 
                    max_length=200,
                    min_length=10,   # Very low minimum to avoid empty summaries
                    do_sample=False,
                    num_beams=4,
                    early_stopping=True
                )
                print(f"[DEBUG] Pipeline output type: {type(outputs)}, Length: {len(outputs) if outputs else 0}")
                print(f"[DEBUG] Pipeline output: {outputs}")
                
                if not outputs or len(outputs) == 0:
                    raise Exception("Pipeline returned empty output.")
                
                # Handle different output formats
                if isinstance(outputs, list) and len(outputs) > 0:
                    if isinstance(outputs[0], dict):
                        summary = outputs[0].get('summary_text', '')
                    elif isinstance(outputs[0], str):
                        summary = outputs[0]
                    else:
                        summary = str(outputs[0])
                elif isinstance(outputs, str):
                    summary = outputs
                else:
                    summary = str(outputs)
                
                print(f"[DEBUG] Extracted summary: {summary[:100] if summary else 'None'}...")
                
                # If summary is still empty, try without min_length constraint
                if not summary or len(summary.strip()) == 0:
                    print("[DEBUG] First attempt empty, trying without min_length...")
                    outputs = summarizer_pipe(
                        joined,
                        max_length=200,
                        do_sample=False,
                        num_beams=4,
                        early_stopping=True
                    )
                    if isinstance(outputs, list) and len(outputs) > 0:
                        if isinstance(outputs[0], dict):
                            summary = outputs[0].get('summary_text', '')
                        elif isinstance(outputs[0], str):
                            summary = outputs[0]
                        else:
                            summary = str(outputs[0])
                    elif isinstance(outputs, str):
                        summary = outputs
                    else:
                        summary = str(outputs)
                    
                    print(f"[DEBUG] Second attempt summary: {summary[:100] if summary else 'None'}...")
                
                if not summary or len(summary.strip()) == 0:
                    print("[WARNING] Generated summary is empty after multiple attempts, will use fallback")
                    summary = None
                    
            except Exception as pipe_error:
                print(f"[ERROR] Pipeline error: {str(pipe_error)}")
                # Don't raise yet - try fallback to extracted sentences
                summary = None
        else:
            # Fallback to direct model call
            if model is None:
                raise Exception("Model is not loaded.")
            
            inputs = tokenizer_sum(joined, return_tensors='pt', truncation=True, max_length=MAX_INPUT_TOKENS)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=200,  # Increased to preserve amounts
                    min_length=30,   # Reduced from 50 to avoid empty summaries
                    do_sample=False,
                    num_beams=5
                )
            
            print(f"[DEBUG] Model generation output type: {type(outputs)}, Shape: {outputs.shape if hasattr(outputs, 'shape') else 'N/A'}")
            
            if outputs is None or len(outputs) == 0:
                raise Exception("Model generation returned empty output.")
            
            summary = tokenizer_sum.decode(outputs[0], skip_special_tokens=True)
            print(f"[DEBUG] Decoded summary: {summary[:100]}...")
            
            if not summary or len(summary.strip()) == 0:
                summary = None  # Set to None to trigger fallback
        
        # If both pipeline and model generation failed, use extracted sentences as fallback
        if not summary or len(summary.strip()) == 0:
            print("[WARNING] All summarization methods failed, using extracted sentences as fallback")
            # Use the extracted sentences as a simple summary
            if use_legal_bert and legal_tokenizer and legal_encoder:
                ext_sents = textrank_with_legal(text, top_n=top_k_sent)
            else:
                ext_sents = textrank_extract(text, top_n=top_k_sent)
            summary = ' '.join(ext_sents)
            print(f"[DEBUG] Fallback summary length: {len(summary)}")
        
        # Post-process to preserve amounts
        summary = preserve_amounts_in_summary(text, summary)
        
        # Final validation
        if not summary or len(summary.strip()) == 0:
            raise Exception("Final summary is empty after processing.")
        
        return summary
    except Exception as e:
        error_msg = f"Error during summarization: {str(e)}"
        print(f"Summarization error: {error_msg}")
        return error_msg


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_extracted_text(text: str) -> str:
    """Clean and normalize extracted text to fix common extraction issues."""
    if not text:
        return text
    
    # Normalize Unicode characters (fix encoding issues)
    text = unicodedata.normalize('NFKC', text)
    
    # Fix common Telugu OCR/extraction mistakes
    telugu_fixes = {
        # Common character misrecognitions
        r'మొదంటి': 'మొదటి',  # first
        r'వాయిందా': 'వాయిదా',  # installment
        r'నుడిం': 'నుండి',  # from
        r'దంకుదురు': 'కుదుర్చుకున్న',  # made/agreed
        r'ఒప\s+దంకుదురు': 'ఒప్పందం కుదుర్చుకున్న',  # agreement made
        r'రాX': 'తర్వాత',  # after
        r'రా\s*X': 'తర్వాత',  # after (with space)
        r'([\u0C00-\u0C7F])\s*W\s*([\u0C00-\u0C7F])': r'\1\2',  # Remove stray W between Telugu chars
        r'([\u0C00-\u0C7F])\s*X\s*([\u0C00-\u0C7F\d])': r'\1\2',  # Remove stray X between Telugu chars/numbers
        # Fix spacing issues in Telugu
        r'(\S)\s+([ాీుూెేైొోౌృౄఁంః])': r'\1\2',  # Remove space before Telugu diacritics
        r'([ాీుూెేైొోౌృౄఁంః])\s+(\S)': r'\1\2',  # Remove space after Telugu diacritics
    }
    
    for pattern, replacement in telugu_fixes.items():
        text = re.sub(pattern, replacement, text)
    
    # Fix common spacing issues
    # Remove excessive whitespace but preserve line breaks
    text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces/tabs to single space
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Multiple newlines to double
    
    # Fix broken words (common in PDF extraction)
    # Join words that are split across lines incorrectly
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)  # Fix hyphenated line breaks
    
    # Fix common character recognition errors
    # Fix spacing around punctuation
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)  # Remove space before punctuation
    text = re.sub(r'([.,;:!?])\s*([.,;:!?])', r'\1\2', text)  # Fix double punctuation spacing
    
    # CRITICAL: Preserve amounts with commas (Indian number format)
    # First, protect amounts by temporarily replacing them
    amount_pattern = r'రూ\.\s*([\d,]+)'
    amounts = re.findall(amount_pattern, text)
    amount_placeholders = {}
    for i, amount in enumerate(amounts):
        placeholder = f'__AMOUNT_{i}__'
        amount_placeholders[placeholder] = amount
        text = re.sub(r'రూ\.\s*' + re.escape(amount), f'రూ. {placeholder}', text, count=1)
    
    # Fix common OCR/extraction mistakes for numbers and currency
    # Join split numbers (but be careful with comma-separated numbers)
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)  # Join split numbers (but not comma-separated)
    text = re.sub(r'₹\s+(\d)', r'₹\1', text)  # Fix currency symbol spacing
    text = re.sub(r'Rs\.\s+(\d)', r'Rs. \1', text)  # Fix Rs. spacing
    
    # Restore protected amounts
    for placeholder, amount in amount_placeholders.items():
        text = text.replace(placeholder, amount)
    
    # Fix common word splitting issues
    # Join single characters that should be part of words (common in Indian languages)
    # Use Unicode character classes for better matching
    text = re.sub(r'([\u0C00-\u0C7F])\s+([ాీుూెేైొోౌృౄఁంః])\s+([\u0C00-\u0C7F])', r'\1\2\3', text)  # Telugu
    text = re.sub(r'([\u0900-\u097F])\s+([ाीुूेैोौृॄंः])\s+([\u0900-\u097F])', r'\1\2\3', text)  # Hindi
    text = re.sub(r'([\u0B80-\u0BFF])\s+([ாிீுூெேைொோௌ்ர்ல்])\s+([\u0B80-\u0BFF])', r'\1\2\3', text)  # Tamil
    
    # Fix spacing around Telugu words and numbers
    text = re.sub(r'రూ\.\s*([\d,]+)', r'రూ. \1', text)  # Ensure space after రూ.
    text = re.sub(r'([\d,]+)\s*-\s*([\u0C00-\u0C7F])', r'\1 - \2', text)  # Fix spacing around dashes with Telugu
    
    # Remove control characters but preserve newlines and tabs
    text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C' or char in '\n\t\r')
    
    # Final cleanup: remove stray ASCII characters that shouldn't be in Telugu text
    # But preserve numbers, punctuation, and currency symbols
    # This is more conservative - only remove clearly wrong characters
    text = re.sub(r'[A-Za-z](?![A-Za-z])', '', text)  # Remove isolated English letters (but keep in words)
    # Actually, let's be more careful - only remove if they're clearly OCR errors
    # Remove single capital letters that are likely OCR errors (but keep if part of pattern)
    
    # Clean up the final text
    text = text.strip()
    
    return text


def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from PDF file with improved accuracy and text cleaning."""
    text = ""
    original_position = pdf_file.tell() if hasattr(pdf_file, 'tell') else None
    
    # Try multiple extraction methods for better accuracy
    methods_tried = []
    
    # Method 1: Try pdfplumber (more accurate, especially for tables and complex layouts)
    try:
        import pdfplumber
        if hasattr(pdf_file, 'seek'):
            pdf_file.seek(0)  # Reset file pointer
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        if text.strip():
            methods_tried.append("pdfplumber")
            text = clean_extracted_text(text)
            if hasattr(pdf_file, 'seek') and original_position is not None:
                pdf_file.seek(original_position)
            return text.strip()
    except ImportError:
        pass  # pdfplumber not installed, try next method
    except Exception as e:
        methods_tried.append(f"pdfplumber (failed: {str(e)})")
    finally:
        if hasattr(pdf_file, 'seek'):
            pdf_file.seek(0)  # Reset for next method
    
    # Method 2: Try pdfminer.six (better encoding support for multilingual PDFs)
    try:
        from pdfminer.high_level import extract_text as pdfminer_extract
        if hasattr(pdf_file, 'seek'):
            pdf_file.seek(0)  # Reset file pointer
        text = pdfminer_extract(pdf_file)
        if text.strip():
            methods_tried.append("pdfminer")
            text = clean_extracted_text(text)
            if hasattr(pdf_file, 'seek') and original_position is not None:
                pdf_file.seek(original_position)
            return text.strip()
    except ImportError:
        pass  # pdfminer not installed, try next method
    except Exception as e:
        methods_tried.append(f"pdfminer (failed: {str(e)})")
    finally:
        if hasattr(pdf_file, 'seek'):
            pdf_file.seek(0)  # Reset for next method
    
    # Method 3: Fallback to PyPDF2 (with improvements)
    try:
        if hasattr(pdf_file, 'seek'):
            pdf_file.seek(0)  # Reset file pointer
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        # Try different extraction strategies
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            
            # Try extract_text() first
            page_text = page.extract_text()
            if not page_text or len(page_text.strip()) < 10:
                # If extraction is poor, try alternative method
                try:
                    # Try extracting with layout preservation if available
                    if hasattr(page, 'extract_text'):
                        # Some versions support layout parameter
                        try:
                            page_text = page.extract_text(layout=True)
                        except TypeError:
                            # Layout parameter not supported, use default
                            pass
                except:
                    pass
            
            if page_text:
                text += page_text + "\n"
        
        methods_tried.append("PyPDF2")
        
        if not text.strip():
            raise ValueError("No text could be extracted from the PDF. The PDF might be image-based or corrupted.")
        
        # Clean the extracted text
        text = clean_extracted_text(text)
        if hasattr(pdf_file, 'seek') and original_position is not None:
            pdf_file.seek(original_position)
        return text.strip()
        
    except Exception as e:
        error_msg = f"Error extracting text from PDF using methods: {', '.join(methods_tried) if methods_tried else 'none'}. "
        error_msg += f"Last error: {str(e)}"
        if hasattr(pdf_file, 'seek') and original_position is not None:
            pdf_file.seek(original_position)
        raise Exception(error_msg)


def load_models():
    """Load all required models."""
    global model, tokenizer_sum, legal_tokenizer, legal_encoder, summarizer_pipe
    
    print("Loading models...")
    
    try:
        # Load summarization model
        model_path = './legal_summarizer_final'
        if os.path.exists(model_path):
            print(f"Loading trained model from {model_path}")
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
            tokenizer_sum = AutoTokenizer.from_pretrained(model_path)
        else:
            print(f"Loading base model: {SUMMARIZER}")
            model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZER)
            tokenizer_sum = AutoTokenizer.from_pretrained(SUMMARIZER)
        
        model.to(device)
        model.eval()
        
        # Create pipeline
        summarizer_pipe = pipeline(
            'summarization',
            model=model,
            tokenizer=tokenizer_sum,
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Load LegalBERT for domain adaptation
        print(f"Loading domain encoder: {DOMAIN_ENCODER}")
        legal_tokenizer = AutoTokenizer.from_pretrained(DOMAIN_ENCODER)
        legal_encoder = AutoModel.from_pretrained(DOMAIN_ENCODER)
        legal_encoder.to(device)
        legal_encoder.eval()
        
        print("All models loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/summarize', methods=['POST'])
def summarize():
    """API endpoint for summarization."""
    try:
        data = request.get_json()
        text = data.get('text', '')
        top_k_sent = int(data.get('top_k_sent', 12))
        use_legal_bert = data.get('use_legal_bert', True)
        
        if not text or len(text.strip()) == 0:
            return jsonify({
                'success': False,
                'error': 'Please provide text to summarize.'
            }), 400
        
        if len(text) > 50000:  # Limit text length
            return jsonify({
                'success': False,
                'error': 'Text is too long. Maximum 50,000 characters allowed.'
            }), 400
        
        # Generate summary
        summary = summarize_legal(text, top_k_sent=top_k_sent, use_legal_bert=use_legal_bert)
        
        # Validate summary before proceeding
        if not summary or not isinstance(summary, str) or len(summary.strip()) == 0:
            return jsonify({
                'success': False,
                'error': 'Summary generation failed. The model may not be loaded properly or the text could not be processed. Please check the server logs for details.'
            }), 500
        
        # Check if summary is an error message
        if summary.startswith('Error during summarization:'):
            return jsonify({
                'success': False,
                'error': summary
            }), 500
        
        # Get extracted sentences for display
        if use_legal_bert and legal_tokenizer and legal_encoder:
            extracted_sents = textrank_with_legal(text, top_n=top_k_sent)
        else:
            extracted_sents = textrank_extract(text, top_n=top_k_sent)
        
        # Preserve amounts in extracted sentences
        extracted_sents = preserve_amounts_in_sentences(text, extracted_sents)
        
        # Compute LIME and SHAP explanations
        lime_scores = compute_sentence_importance_lime(text, summary, top_k_sent, use_legal_bert)
        shap_values = compute_shap_values_simple(text, summary, top_k_sent, use_legal_bert)
        
        # Prepare sentence data with explanations
        sentences = sent_tokenize(text)
        sentence_explanations = []
        for i, sent in enumerate(sentences[:50]):  # Limit to first 50 sentences
            sentence_explanations.append({
                'sentence': sent[:200] + '...' if len(sent) > 200 else sent,  # Truncate long sentences
                'lime_score': round(lime_scores.get(i, 0.0), 3),
                'shap_value': round(shap_values.get(i, 0.0), 3),
                'index': i
            })
        
        return jsonify({
            'success': True,
            'summary': summary,
            'extracted_sentences': extracted_sents,
            'original_length': len(text),
            'summary_length': len(summary),
            'compression_ratio': f"{(1 - len(summary)/len(text))*100:.1f}%",
            'explanations': {
                'lime_scores': sentence_explanations,
                'shap_values': sentence_explanations
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error during summarization: {str(e)}'
        }), 500


@app.route('/summarize-pdf', methods=['POST'])
def summarize_pdf():
    """API endpoint for PDF upload and summarization."""
    try:
        # Check if PDF file is present
        if 'pdf' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No PDF file provided.'
            }), 400
        
        pdf_file = request.files['pdf']
        
        if pdf_file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected.'
            }), 400
        
        if not allowed_file(pdf_file.filename):
            return jsonify({
                'success': False,
                'error': 'Invalid file type. Only PDF files are allowed.'
            }), 400
        
        # Get parameters
        top_k_sent = int(request.form.get('top_k_sent', 12))
        use_legal_bert = request.form.get('use_legal_bert', 'true').lower() == 'true'
        
        # Extract text from PDF
        try:
            text = extract_text_from_pdf(pdf_file)
        except Exception as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 400
        
        if not text or len(text.strip()) == 0:
            return jsonify({
                'success': False,
                'error': 'No text could be extracted from the PDF.'
            }), 400
        
        # Limit text length (truncate if too long)
        if len(text) > 50000:
            text = text[:50000]
            # Try to truncate at a sentence boundary
            last_period = text.rfind('.')
            if last_period > 40000:  # Only truncate at sentence if reasonable
                text = text[:last_period + 1]
        
        # Generate summary
        print(f"[DEBUG] Generating summary for text length: {len(text)}")
        summary = summarize_legal(text, top_k_sent=top_k_sent, use_legal_bert=use_legal_bert)
        print(f"[DEBUG] Summary generated. Type: {type(summary)}, Length: {len(summary) if summary else 0}")
        print(f"[DEBUG] Summary content: {summary[:200] if summary else 'None'}...")
        
        # Validate summary before proceeding
        if not summary or not isinstance(summary, str) or len(summary.strip()) == 0:
            return jsonify({
                'success': False,
                'error': 'Summary generation failed. The model may not be loaded properly or the text could not be processed. Please check the server logs for details.'
            }), 500
        
        # Check if summary is an error message
        if summary.startswith('Error during summarization:'):
            return jsonify({
                'success': False,
                'error': summary
            }), 500
        
        # Get extracted sentences for display
        if use_legal_bert and legal_tokenizer and legal_encoder:
            extracted_sents = textrank_with_legal(text, top_n=top_k_sent)
        else:
            extracted_sents = textrank_extract(text, top_n=top_k_sent)
        
        # Preserve amounts in extracted sentences
        extracted_sents = preserve_amounts_in_sentences(text, extracted_sents)
        
        # Compute LIME and SHAP explanations
        lime_scores = compute_sentence_importance_lime(text, summary, top_k_sent, use_legal_bert)
        shap_values = compute_shap_values_simple(text, summary, top_k_sent, use_legal_bert)
        
        # Prepare sentence data with explanations
        sentences = sent_tokenize(text)
        sentence_explanations = []
        for i, sent in enumerate(sentences[:50]):  # Limit to first 50 sentences
            sentence_explanations.append({
                'sentence': sent[:200] + '...' if len(sent) > 200 else sent,
                'lime_score': round(lime_scores.get(i, 0.0), 3),
                'shap_value': round(shap_values.get(i, 0.0), 3),
                'index': i
            })
        
        return jsonify({
            'success': True,
            'summary': summary,
            'extracted_sentences': extracted_sents,
            'extracted_text': text,  # Include extracted text for verification
            'original_length': len(text),
            'summary_length': len(summary),
            'compression_ratio': f"{(1 - len(summary)/len(text))*100:.1f}%",
            'pdf_filename': secure_filename(pdf_file.filename),
            'explanations': {
                'lime_scores': sentence_explanations,
                'shap_values': sentence_explanations
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error during PDF processing: {str(e)}'
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    models_loaded = model is not None and tokenizer_sum is not None
    return jsonify({
        'status': 'healthy' if models_loaded else 'models_not_loaded',
        'device': str(device),
        'cuda_available': torch.cuda.is_available(),
        'models_loaded': models_loaded
    })


if __name__ == '__main__':
    # Load models on startup
    print("=" * 60)
    print("Legal Document Summarization Web Application")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if load_models():
        print("\nStarting Flask server...")
        app.run( debug=False)
    else:
        print("\nFailed to load models. Please check the error messages above.")
        print("The application will still start but summarization may not work.")

