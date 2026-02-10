"""
LLM-based Receipt Analyzer
==========================
Uses LLM to analyze, structure, and provide insights from OCR text.
"""

import os
import json
from typing import Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()


class ReceiptAnalyzer:
    """Analyze receipt text using LLM."""
    
    SYSTEM_PROMPT = """Bạn là một AI chuyên phân tích hóa đơn mua hàng Việt Nam.

Nhiệm vụ của bạn:
1. Sửa lỗi OCR (ví dụ: "Cơca Cola" → "Coca Cola", "l00.000" → "100.000")
2. Trích xuất thông tin có cấu trúc
3. Phân loại chi tiêu (ăn uống, mua sắm, dịch vụ, etc.)
4. Tính toán và xác nhận tổng tiền

Trả về JSON với format sau:
{
    "store_info": {
        "name": "Tên cửa hàng",
        "address": "Địa chỉ (nếu có)",
        "phone": "Số điện thoại (nếu có)"
    },
    "transaction_info": {
        "date": "DD/MM/YYYY",
        "time": "HH:MM",
        "receipt_number": "Số hóa đơn (nếu có)"
    },
    "items": [
        {
            "name": "Tên sản phẩm (đã sửa lỗi)",
            "quantity": 1,
            "unit_price": 10000,
            "total_price": 10000
        }
    ],
    "payment": {
        "subtotal": 100000,
        "tax": 10000,
        "discount": 0,
        "total": 110000,
        "method": "Tiền mặt/Thẻ/Chuyển khoản"
    },
    "category": "Ăn uống/Mua sắm/Dịch vụ/Khác",
    "insights": "Nhận xét ngắn gọn về hóa đơn này"
}

Lưu ý:
- Giá tiền là số nguyên (VND), không có dấu chấm phẩn cách
- Nếu không có thông tin, dùng null
- Luôn trả về JSON hợp lệ, không có text thừa"""

    def __init__(
        self,
        provider: str = "gemini",
        model: str = None,
        api_key: str = None
    ):
        """
        Initialize LLM analyzer.
        
        Args:
            provider: LLM provider ('gemini', 'openai', 'ollama')
            model: Model name (defaults based on provider)
            api_key: API key (or load from environment)
        """
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.client = self._initialize_client()
        
    def _initialize_client(self):
        """Initialize the LLM client based on provider."""
        if self.provider == "gemini":
            return self._init_gemini()
        elif self.provider == "openai":
            return self._init_openai()
        elif self.provider == "ollama":
            return self._init_ollama()
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _init_gemini(self):
        """Initialize Google Gemini."""
        try:
            import google.generativeai as genai
            
            api_key = self.api_key or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "GOOGLE_API_KEY not found. Set it in .env file or pass directly."
                )
            
            genai.configure(api_key=api_key)
            
            # Use gemini-2.5-flash (has quota, faster, better)
            model_name = self.model or "gemini-2.5-flash"
            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=self.SYSTEM_PROMPT
            )
            
            print(f"✅ Gemini initialized with model: {model_name}")
            return model
            
        except ImportError:
            raise ImportError("Install google-generativeai: pip install google-generativeai")
    
    def _init_openai(self):
        """Initialize OpenAI."""
        try:
            from openai import OpenAI
            
            api_key = self.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY not found. Set it in .env file or pass directly."
                )
            
            client = OpenAI(api_key=api_key)
            self.model = self.model or "gpt-4o-mini"
            
            print(f"OpenAI initialized with model: {self.model}")
            return client
            
        except ImportError:
            raise ImportError("Install openai: pip install openai")
    
    def _init_ollama(self):
        """Initialize Ollama (local LLM)."""
        try:
            import ollama
            
            self.model = self.model or "llama3.2"
            
            # Test connection
            ollama.list()
            print(f"Ollama initialized with model: {self.model}")
            return ollama
            
        except ImportError:
            raise ImportError("Install ollama: pip install ollama")
        except Exception as e:
            raise ConnectionError(f"Could not connect to Ollama. Is it running? Error: {e}")
    
    def analyze(self, ocr_text: str, raw_regions: List[Dict] = None) -> Dict:
        """
        Analyze OCR text using LLM.
        
        Args:
            ocr_text: Raw text from OCR
            raw_regions: Optional list of detected regions with text
            
        Returns:
            Structured receipt data as dictionary
        """
        # Build prompt
        prompt = self._build_prompt(ocr_text, raw_regions)
        
        # Get response based on provider
        if self.provider == "gemini":
            response = self._query_gemini(prompt)
        elif self.provider == "openai":
            response = self._query_openai(prompt)
        else:
            response = self._query_ollama(prompt)
        
        # Parse JSON response
        result = self._parse_response(response)
        
        return result
    
    def _build_prompt(self, ocr_text: str, raw_regions: List[Dict] = None) -> str:
        """Build the analysis prompt."""
        prompt = f"""Phân tích hóa đơn sau và trả về JSON:

=== TEXT TỪ OCR ===
{ocr_text}
"""
        
        if raw_regions:
            prompt += "\n=== CÁC VÙNG DETECT ĐƯỢC ===\n"
            for region in raw_regions:
                prompt += f"[{region.get('class_name', 'unknown')}]: {region.get('text', '')}\n"
        
        prompt += "\nTrả về JSON theo format đã định."
        
        return prompt
    
    def _query_gemini(self, prompt: str) -> str:
        """Query Gemini API."""
        response = self.client.generate_content(
            prompt,
            generation_config={
                "temperature": 0.0,  # Faster, more deterministic
                "max_output_tokens": 4096,  # Increase for complete JSON
                "top_p": 1.0,
                "top_k": 1,
            }
        )
        return response.text
    
    def _query_openai(self, prompt: str) -> str:
        """Query OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=2048
        )
        return response.choices[0].message.content
    
    def _query_ollama(self, prompt: str) -> str:
        """Query Ollama (local)."""
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
        return response["message"]["content"]
    
    def _parse_response(self, response: str) -> Dict:
        """Parse LLM response to extract JSON."""
        # Try to find JSON in response
        response = response.strip()
        
        # Remove markdown code blocks if present
        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]
        
        if response.endswith("```"):
            response = response[:-3]
        
        response = response.strip()
        
        # Try to extract JSON from partial response
        if not response.endswith("}"):
            # Find last complete closing brace
            brace_count = 0
            last_valid_pos = -1
            for i, char in enumerate(response):
                if char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        last_valid_pos = i
            
            if last_valid_pos > 0:
                response = response[:last_valid_pos + 1]
        
        try:
            result = json.loads(response)
            result["_parsing_success"] = True
            return result
        except json.JSONDecodeError as e:
            # Try to fix common JSON issues
            try:
                # Add missing closing braces
                import re
                open_braces = response.count("{")
                close_braces = response.count("}")
                if open_braces > close_braces:
                    response += "}" * (open_braces - close_braces)
                
                result = json.loads(response)
                result["_parsing_success"] = True
                result["_fixed"] = True
                return result
            except:
                # Return raw response if all parsing fails
                return {
                    "_parsing_success": False,
                    "_raw_response": response[:500],  # Truncate for display
                    "_error": str(e)
                }
    
    def chat(self, question: str, receipt_data: Dict) -> str:
        """
        Chat about a receipt (ask questions, get insights).
        
        Args:
            question: User's question about the receipt
            receipt_data: Previously analyzed receipt data
            
        Returns:
            LLM response to the question
        """
        prompt = f"""Dựa trên hóa đơn sau, trả lời câu hỏi của người dùng:

=== DỮ LIỆU HÓA ĐƠN ===
{json.dumps(receipt_data, ensure_ascii=False, indent=2)}

=== CÂU HỎI ===
{question}

Trả lời ngắn gọn, chính xác bằng tiếng Việt."""

        if self.provider == "gemini":
            response = self.client.generate_content(prompt)
            return response.text
        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content
        else:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"]


# Mock analyzer for testing without API key
class MockReceiptAnalyzer:
    """Mock analyzer for testing without LLM API."""
    
    def analyze(self, ocr_text: str, raw_regions: List[Dict] = None) -> Dict:
        """Return mock structured data."""
        return {
            "store_info": {
                "name": "Cửa hàng Demo",
                "address": "123 Đường ABC, Quận 1, TP.HCM",
                "phone": "0123456789"
            },
            "transaction_info": {
                "date": "01/01/2024",
                "time": "10:30",
                "receipt_number": "HD001"
            },
            "items": [
                {
                    "name": "Sản phẩm A",
                    "quantity": 2,
                    "unit_price": 50000,
                    "total_price": 100000
                },
                {
                    "name": "Sản phẩm B",
                    "quantity": 1,
                    "unit_price": 75000,
                    "total_price": 75000
                }
            ],
            "payment": {
                "subtotal": 175000,
                "tax": 17500,
                "discount": 0,
                "total": 192500,
                "method": "Tiền mặt"
            },
            "category": "Mua sắm",
            "insights": "Đây là dữ liệu mock để test. Cần API key để phân tích thực.",
            "_mock": True,
            "_raw_ocr": ocr_text
        }
    
    def chat(self, question: str, receipt_data: Dict) -> str:
        return f"[Mock Response] Bạn hỏi: {question}"


if __name__ == "__main__":
    print("Testing Receipt Analyzer...")
    
    # Test with mock
    mock = MockReceiptAnalyzer()
    result = mock.analyze("Test OCR text")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print("\nTo use real LLM, set GOOGLE_API_KEY in .env file")
