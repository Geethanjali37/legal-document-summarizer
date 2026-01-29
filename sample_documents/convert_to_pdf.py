#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script to convert text files to PDF format
Requires: reportlab (install with: pip install reportlab)
"""

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.units import inch
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    print("Warning: reportlab not installed. Install with: pip install reportlab")
    print("Alternatively, you can use the text files directly in the text input field.")

import os
import sys

def create_pdf_from_text(text_file, output_pdf, font_name='Helvetica'):
    """Create a PDF from a text file."""
    if not REPORTLAB_AVAILABLE:
        print(f"Cannot create PDF for {text_file}. reportlab is not installed.")
        return False
    
    try:
        # Read the text file
        with open(text_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Create PDF
        doc = SimpleDocTemplate(output_pdf, pagesize=A4)
        story = []
        styles = getSampleStyleSheet()
        
        # Create a style that supports Unicode
        style = ParagraphStyle(
            'CustomStyle',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=11,
            leading=14,
            encoding='utf-8'
        )
        
        # Split content into paragraphs
        paragraphs = content.split('\n\n')
        
        for para in paragraphs:
            if para.strip():
                # Replace newlines within paragraphs with spaces
                para_text = para.replace('\n', ' ')
                p = Paragraph(para_text, style)
                story.append(p)
                story.append(Spacer(1, 0.2*inch))
        
        # Build PDF
        doc.build(story)
        print(f"✓ Created: {output_pdf}")
        return True
        
    except Exception as e:
        print(f"Error creating PDF for {text_file}: {str(e)}")
        return False

def main():
    """Convert all text files to PDF."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    files_to_convert = [
        ('sample_telugu.txt', 'sample_telugu.pdf'),
        ('sample_hindi.txt', 'sample_hindi.pdf'),
        ('sample_tamil.txt', 'sample_tamil.pdf')
    ]
    
    print("Converting text files to PDF...")
    print("=" * 50)
    
    success_count = 0
    for text_file, pdf_file in files_to_convert:
        text_path = os.path.join(script_dir, text_file)
        pdf_path = os.path.join(script_dir, pdf_file)
        
        if os.path.exists(text_path):
            if create_pdf_from_text(text_path, pdf_path):
                success_count += 1
        else:
            print(f"✗ File not found: {text_path}")
    
    print("=" * 50)
    print(f"Conversion complete: {success_count}/{len(files_to_convert)} files converted")
    
    if success_count < len(files_to_convert) and not REPORTLAB_AVAILABLE:
        print("\nNote: To create PDFs, install reportlab:")
        print("  pip install reportlab")
        print("\nAlternatively, you can use the text files directly in the web interface.")

if __name__ == '__main__':
    main()

