"""리랭커. 후보 문서를 (쿼리, 문서) 쌍으로 다시 점수 매겨 상위만 남긴다.

  bge-v2-m3     BAAI/bge-reranker-v2-m3          다국어 cross-encoder 기준선
  bge-v2-m3-ko  dragonkue/bge-reranker-v2-m3-ko  한국어 파인튜닝판
  qwen3-0.6b / qwen3-4b  Qwen/Qwen3-Reranker-*   yes/no 로짓 방식. 교철님 실험 최고 성능(4B)
"""
from dense import doc_text

CROSS_ENCODERS = {
    "bge-v2-m3": "BAAI/bge-reranker-v2-m3",
    "bge-v2-m3-ko": "dragonkue/bge-reranker-v2-m3-ko",
}
QWEN3 = {
    "qwen3-0.6b": "Qwen/Qwen3-Reranker-0.6B",
    "qwen3-4b": "Qwen/Qwen3-Reranker-4B",
}
RERANKERS = [*CROSS_ENCODERS, *QWEN3]

LEGAL_INSTRUCT = "주어진 변호사시험 문제(또는 지문)의 정오를 판단하는 데 필요한 법조문이나 판례인지 판단하라"


class CrossEncoderReranker:
    def __init__(self, name, max_len=512, batch_size=16):
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(CROSS_ENCODERS.get(name, name), max_length=max_len)  # 별칭 또는 Hugging Face id
        if torch.cuda.is_available():
            self.model.model.half()
        self.batch_size = batch_size

    def scores(self, query, docs):
        return self.model.predict([(query, doc_text(d)) for d in docs], batch_size=self.batch_size).tolist()


class Qwen3Reranker:
    """Qwen3-Reranker 모델 카드의 공식 사용법을 그대로 따른다."""
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
              "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
              "<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, max_len=1024, batch_size=8, dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        hf = QWEN3[name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(hf, padding_side="left")
        dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=dtype).to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_len, self.batch_size = max_len, batch_size

    def _inputs(self, pairs):
        body_len = self.max_len - len(self.prefix_ids) - len(self.suffix_ids)
        enc = self.tok(pairs, padding=False, truncation="longest_first", max_length=body_len,
                       return_attention_mask=False)
        enc["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in enc["input_ids"]]
        enc = self.tok.pad(enc, padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def scores(self, query, docs):
        pairs = [f"<Instruct>: {LEGAL_INSTRUCT}\n<Query>: {query}\n<Document>: {doc_text(d)}" for d in docs]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                logits = self.model(**self._inputs(pairs[i:i + self.batch_size])).logits[:, -1, :]
                yn = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                out += self.torch.log_softmax(yn, dim=1)[:, 1].exp().tolist()
        return out


def load_reranker(name):
    return Qwen3Reranker(name) if name in QWEN3 else CrossEncoderReranker(name)
