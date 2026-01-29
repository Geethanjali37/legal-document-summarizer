# Sample Legal Documents

This folder contains sample legal documents in three different languages for testing the Legal Document Summarization system.

## Files

1. **sample_telugu.txt** - Sample sales agreement in Telugu
2. **sample_hindi.txt** - Sample sales agreement in Hindi  
3. **sample_tamil.txt** - Sample sales agreement in Tamil

## Usage

### Option 1: Direct Text Input
You can copy and paste the content from these text files directly into the text input field on the web interface.

### Option 2: Convert to PDF
Use the provided `convert_to_pdf.py` script to convert these text files to PDF format for testing the PDF upload feature.

```bash
python convert_to_pdf.py
```

This will generate:
- `sample_telugu.pdf`
- `sample_hindi.pdf`
- `sample_tamil.pdf`

## Document Content

Each document contains:
- A sales agreement template
- Property details (building, area, price)
- Payment terms (installments)
- Guarantee clauses
- Property transfer conditions
- Dispute resolution clauses
- Signature sections

These documents are suitable for testing the summarization system's ability to handle:
- Multi-language content
- Legal terminology
- Structured agreements
- Financial information

