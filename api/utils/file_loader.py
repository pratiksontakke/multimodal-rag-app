# api/utils/file_loader.py
from langchain_community.document_loaders import (
    Docx2txtLoader,
    UnstructuredHTMLLoader,
    UnstructuredPowerPointLoader,
    CSVLoader,
    NotebookLoader,
    UnstructuredExcelLoader,
)
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import List
import os
import base64
import fitz 

from ..config.settings import settings

# --- CONSTANTS ---
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

TEXT_LOADER_MAPPING = {
    ".docx": (Docx2txtLoader, {}),
    ".html": (UnstructuredHTMLLoader, {}),
    ".pptx": (UnstructuredPowerPointLoader, {}),
    ".csv": (CSVLoader, {"encoding": "utf-8"}),
    ".xlsx": (UnstructuredExcelLoader, {}),
    ".ipynb": (NotebookLoader, {}),
}


def get_image_description(image_bytes: bytes, source_filename: str, page_num: int = None) -> Document:
    """
    Sends image bytes to the configured Gemini Vision model and returns its description.

    Args:
        image_bytes: The raw bytes of the image.
        source_filename: The name of the source file for metadata.
        page_num: The page number if the image is from a document.

    Returns:
        A LangChain Document containing the image description or an error message.
    """
    llm = ChatGoogleGenerativeAI(
        model=settings.VISION_MODEL_NAME,
        google_api_key=settings.GEMINI_API_KEY
    )

    prompt_text = (
        "Analyze the following image. Provide a detailed description in a structured format. "
        "Your response should be a clear and concise summary of the image's content. "
        "Include these sections:\n"
        "1.  **Summary:** A brief, one-sentence overview of the image.\n"
        "2.  **Detailed Description:** A paragraph describing all visual elements, colors, and the overall scene.\n"
        "3.  **Text Extraction:** If any text is present in the image, transcribe it verbatim here. If there is no text, state 'No text found'."
    )

    prompt_message = HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('utf-8')}",
            },
        ]
    )

    try:
        response = llm.invoke([prompt_message])
        content = response.content
        if not content:
            content = "Vision model returned no description. The image may have been blocked or could not be processed."
    except Exception as e:
        content = f"Error processing image with vision model: {e}"

    metadata = {"source": source_filename, "modality": "image"}
    if page_num is not None:
        metadata["page"] = page_num

    return Document(
        page_content=f"Image Content Description: {content}",
        metadata=metadata
    )


def process_pdf_with_images(file_path: str) -> List[Document]:
    """
    Extracts both text and embedded images from a PDF file using PyMuPDF.

    Args:
        file_path: The path to the PDF file.

    Returns:
        A list of Document objects for both text and image content.
    """
    doc = fitz.open(file_path)
    all_docs = []
    
    for page_num, page in enumerate(doc, start=1):
        # 1. Extract and add text content
        text = page.get_text()
        if text.strip():
            all_docs.append(
                Document(page_content=text, metadata={"source": os.path.basename(file_path), "page": page_num})
            )

        # 2. Extract and process embedded images
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            
            image_doc = get_image_description(
                image_bytes=image_bytes,
                source_filename=os.path.basename(file_path),
                page_num=page_num
            )
            all_docs.append(image_doc)
            
    return all_docs


def load_document(file_path: str) -> List[Document]:
    """
    Loads a document by routing it to the correct handler based on its extension.
    """
    ext = "." + file_path.rsplit(".", 1)[-1].lower()
    
    if ext in IMAGE_EXTENSIONS:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
        return [get_image_description(image_bytes, os.path.basename(file_path))]
    
    if ext == ".pdf":
        return process_pdf_with_images(file_path)
    
    if ext in TEXT_LOADER_MAPPING:
        loader_class, loader_args = TEXT_LOADER_MAPPING[ext]
        loader = loader_class(file_path, **loader_args)
        return loader.load()
        
    raise ValueError(f"Unsupported file extension: '{ext}'")