from typing import List, Dict
from pathlib import Path
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentLoader:
    """Load and parse different document formats"""
    
    def __init__(self):
        self.supported_formats = {'.pdf', '.txt', '.docx', '.csv', '.json'}
    
    def load_pdf(self, file_path: str) -> str:
        """Extract text from PDF"""
        try:
            import pypdf
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text() or ""
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            return text
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
            return ""
    
    def load_docx(self, file_path: str) -> str:
        """Extract text from DOCX"""
        try:
            from docx import Document
            doc = Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
            return text
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {e}")
            return ""
    
    def load_txt(self, file_path: str) -> str:
        """Load text file"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                return file.read()
        except Exception as e:
            logger.error(f"Error reading TXT {file_path}: {e}")
            return ""
    
    def load_csv(self, file_path: str) -> str:
        """Convert CSV to text format"""
        try:
            import pandas as pd
            df = pd.read_csv(file_path)
            text = "CSV Data:\n"
            text += df.to_string()
            return text
        except Exception as e:
            logger.error(f"Error reading CSV {file_path}: {e}")
            return ""
    
    def load_json(self, file_path: str) -> str:
        """Load JSON file content as text"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                data = json.load(file)
                return json.dumps(data, indent=2)
        except Exception as e:
            logger.error(f"Error reading JSON {file_path}: {e}")
            return ""
    
    def load_document(self, file_path: str) -> Dict[str, str]:
        """Load any supported document"""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix not in self.supported_formats:
            raise ValueError(f"Unsupported format: {suffix}")
        
        logger.info(f"Loading {file_path}...")
        
        if suffix == '.pdf':
            content = self.load_pdf(file_path)
        elif suffix == '.docx':
            content = self.load_docx(file_path)
        elif suffix == '.txt':
            content = self.load_txt(file_path)
        elif suffix == '.csv':
            content = self.load_csv(file_path)
        elif suffix == '.json':
            content = self.load_json(file_path)
        else:
            content = ""
        
        return {
            'filename': path.name,
            'path': str(file_path),
            'content': content,
            'file_type': suffix
        }

if __name__ == "__main__":
    loader = DocumentLoader()
    print(f"Supported formats: {loader.supported_formats}")
