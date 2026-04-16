from dataclasses import dataclass
from pathlib import Path
import numpy as np
from openai import OpenAI

@dataclass
class Chunk:
    content : str
    source : str
    index : int

class RAGLibrary:
    def __init__(self, client: OpenAI, embedding_model: str, chunk_size: int = 500, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0: 
            raise ValueError("chunk_size must be greater than 0") 
        if chunk_overlap < 0 or chunk_overlap >= chunk_size: 
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size") 
        self.client = client
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.chunk_buffer = ""
        self.split_char = ['\n\n', '\n', '。']
        self.split_index = 0
        
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None

    def load_documents(self, dir_path: str | Path) -> None:
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise ValueError(f"{dir_path} is not a valid directory")
        self.chunks = []
        self.embeddings = None
        for path in dir_path.rglob('*'):
            if path.suffix.lower() not in ['.txt', '.md']:
                continue
            content = path.read_text(encoding='utf-8')
            self.chunk_buffer = ""
            self.split_index = 0
            chunks = self._split_text(content)
            if self.chunk_buffer:
                chunks.append(self.chunk_buffer)
                self.chunk_buffer = ""
            for text in chunks:
                if text:
                    self.chunks.append(Chunk(content=text, source=path.name, index=len(self.chunks)))

    def _split_text_old(self, text: str) -> list[str]:
        text = text.strip() #去掉首尾空白字符
        if not text:
            return []
        chunks : list[str] = []
        step = self.chunk_size - self.chunk_overlap
        for i in range(0, len(text), step):
            chunk = text[i:i+self.chunk_size]
            chunks.append(chunk)
        return chunks

    def _split_text(self, text: str) -> list[str]:
        text = text.strip() #去掉首尾空白字符
        if not text:
            return []
        chunks = []
        text = text.split(self.split_char[self.split_index])
        for string in text:
            if string == "":
                continue
            if len(string) <= self.chunk_size - self.chunk_overlap:
                if len(self.chunk_buffer) + len(string) <= self.chunk_size:
                    self.chunk_buffer += string
                else:
                    chunks.append(self.chunk_buffer)
                    self.chunk_buffer = self.chunk_buffer[-self.chunk_overlap:] + string
            else:
                if self.split_index < len(self.split_char)-1:
                    self.split_index += 1
                    chunks.extend(self._split_text(string))
                    self.split_index -= 1
                else:
                    chunks.extend(self._split_text_old(string))
        return chunks

    
    def create_embeddings(self) -> None:
        if not self.chunks:
            raise ValueError("No chunks to create embeddings for. Please load documents first.")
        batch_size = 8
        vectors: list = []
        for i in range(0, len(self.chunks), batch_size):
            batch_chunks = self.chunks[i:i+batch_size]
            texts = [chunk.content for chunk in batch_chunks]
            response = self.client.embeddings.create(model=self.embedding_model, input=texts)
            vectors.extend(item.embedding for item in response.data)
        self.embeddings = np.array(vectors, dtype=np.float32)

    def save_index(self, file_path: str | Path) -> None:
        if self.embeddings is None:
            raise ValueError("No embeddings to save. Please create embeddings first.")
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(file_path, embeddings=self.embeddings, chunk_contents = np.array([chunk.content for chunk in self.chunks]), 
                 chunk_sources = np.array([chunk.source for chunk in self.chunks]), 
                 chunk_index = np.array([chunk.index for chunk in self.chunks]))
        
    def load_index(self, file_path: str | Path) -> None:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Index file not found: {file_path}") 
        data = np.load(file_path)
        self.embeddings = data['embeddings']
        chunk_contents = data['chunk_contents']
        chunk_sources = data['chunk_sources']
        chunk_indices = data['chunk_index']
        self.chunks = [Chunk(content=content, source=source, index=index) 
                    for content, source, index in zip(chunk_contents, chunk_sources, chunk_indices)]  

    @staticmethod
    def _cosine_similarity(query: np.ndarray, documents: np.ndarray) -> np.ndarray:
        query_norm = np.linalg.norm(query)
        doc_norms = np.linalg.norm(documents, axis=1)
        similarities = np.dot(documents, query) / (doc_norms * query_norm + 1e-10) #加上一个小常数以避免除以零
        return similarities  

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if self.embeddings is None:
            raise ValueError("No embeddings available. Please create or load embeddings first.")
        if top_k <= 0:
            return []
        response = self.client.embeddings.create(model=self.embedding_model, input=[query])
        query_vector = np.array(response.data[0].embedding, dtype=np.float32)
        similarities = self._cosine_similarity(query_vector, self.embeddings)
        top_indices = np.argsort(similarities)[-top_k:][::-1]   #以步长-1逆序取元素
        return [(self.chunks[i], similarities[i]) for i in top_indices]

def load_and_build_rag_library(client: OpenAI, embedding_model: str = "text-embedding-v4", docs_dir: str | Path = "library", 
                               index_path: str | Path = "library/index.npz", verbose: bool = True) -> RAGLibrary:
    docs_dir = Path(docs_dir)
    index_path = Path(index_path)
    rag = RAGLibrary(client, embedding_model)
    if index_path.exists():
        if verbose:
            print(f"Loading existing index from {index_path}...")
        rag.load_index(index_path)
    else:
        if verbose:
            print(f"No existing index found. Building new index from documents in {docs_dir}...")
        rag.load_documents(docs_dir)
        rag.create_embeddings()
        rag.save_index(index_path)
        if verbose:
            print(f"Index built and saved to {index_path}.")
    return rag

def build_context(client: OpenAI, query: str, top_k: int = 5) -> str:
    rag = load_and_build_rag_library(client, docs_dir="library", index_path="library/index.npz", verbose=False)
    results = rag.search(query, top_k)
    context = "\n\n".join([f"来源: {chunk.source}\n内容: {chunk.content}" for chunk, _ in results])
    return context
