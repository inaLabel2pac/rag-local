"""Разбиение документов на фрагменты, токенизация для русского языка и поиск BM25.
Только стандартная библиотека: ничего устанавливать не нужно."""
import math
import re
import hashlib

HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s+.+|((?:Глава|ГЛАВА|Раздел|РАЗДЕЛ|Статья|СТАТЬЯ|"
    r"Приложение|ПРИЛОЖЕНИЕ)\s+[\w.\-№]+.*))$")
POINT_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3})*)[.)]\s+\S")
SENT_RE = re.compile(r"(?<=[.!?;:])\s+")

# ---------------------------------------------------------------- токенизация
STOP = set("""и в во не на с со к ко по о об от до за из у а но или как что это для при же ли бы то так
его ее их ему им мне мы вы он она они был была были быть есть можно нужно надо какой какая какие каким
какое какую кто где когда куда чем если тот эта этот эти этом также только уже еще все всех весь да нет
ни там тут ну нам вам нас вас свой своя свои себя более либо над под про без через между после перед""".split())

SUFFIXES = tuple(sorted("""
ировать ировал ирует ившись ывшись ующий ующая ующее ующие ением ениям ениях ении ения ение ости остью
ость ами ями ого его ому ему ыми ими ией ий ый ой ая яя ое ее ые ие ов ев ом ем ах ях ам ям ую юю ей
ть ти ет ут ют ит ат ят ла ло ли на а я о е у ю ы и ь й""".split(), key=len, reverse=True))


def stem(word):
    """Грубое отсечение окончаний: отпуск/отпуска/отпуском -> одна основа."""
    if word.isdigit() or len(word) <= 3:
        return word
    if word.endswith(("ся", "сь")) and len(word) > 5:
        word = word[:-2]
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[:-len(suf)]
            break
    return word[:6]


def tokenize(text):
    out = []
    for t in re.findall(r"\w+", text.lower().replace("ё", "е")):
        if t in STOP or (len(t) < 2 and not t.isdigit()):
            continue
        out.append(stem(t))
    return out


def chunks_fingerprint(chunks):
    """Стабильный отпечаток порядка и содержимого чанков для проверки vector index."""
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(str(chunk.get("id", "")).encode("utf-8"))
        h.update(b"\0")
        h.update(str(chunk.get("text", "")).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------- BM25
class BM25:
    """Классический BM25 с обратным индексом."""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.docs = docs_tokens
        self.n = len(docs_tokens)
        self.k1, self.b = k1, b
        self.avgdl = (sum(len(d) for d in docs_tokens) / self.n) if self.n else 1.0
        self.avgdl = self.avgdl or 1.0
        self.tf, self.inv, df = [], {}, {}
        for i, d in enumerate(docs_tokens):
            counts = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
                self.inv.setdefault(t, []).append(i)
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def get_scores(self, query_tokens):
        scores = [0.0] * self.n
        for t in set(query_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.inv[t]:
                f = self.tf[i][t]
                dl = len(self.docs[i])
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return scores


def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion: объединяет несколько ранжированных списков."""
    scores = {}
    for ranks in rank_lists:
        for pos, key in enumerate(ranks):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores, key=scores.get, reverse=True)


# ---------------------------------------------------------------- нарезка
def split_long(line, max_chars):
    """Делит слишком длинную строку по предложениям."""
    if len(line) <= max_chars:
        return [line]
    parts, cur = [], ""
    for sent in SENT_RE.split(line):
        if cur and len(cur) + len(sent) + 1 > max_chars:
            parts.append(cur)
            cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur:
        parts.append(cur)
    out = []
    for p in parts:
        while len(p) > int(max_chars * 1.5):
            out.append(p[:max_chars])
            p = p[max_chars:]
        out.append(p)
    return out


class _Buf:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lines, self.size, self.page, self.section = [], 0, None, ""
        self.section_path = []


def _tail_for_overlap(text, max_chars):
    """Возвращает хвост на границе слов/строк для перекрытия соседних чанков."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text if max_chars > 0 else ""
    tail = text[-max_chars:]
    cut = min((p for p in (tail.find("\n"), tail.find(" ")) if p >= 0), default=-1)
    return tail[cut + 1:].strip() if cut >= 0 else tail.strip()


def make_chunks(pages, max_chars=1200, min_chars=200, overlap_chars=0):
    """pages: список (номер_страницы, текст). Режет по главам, статьям и пунктам.
    Возвращает список словарей {text, page, section, section_path}."""
    chunks, buf, section, section_path = [], _Buf(), "", []

    def flush(keep_overlap=False):
        text = "\n".join(buf.lines).strip()
        old_page, old_section, old_path = buf.page, buf.section, list(buf.section_path)
        if text:
            prev = chunks[-1] if chunks else None
            if (prev and len(text) < min_chars and prev["section"] == buf.section
                    and len(prev["text"]) + len(text) <= max_chars * 1.3):
                prev["text"] += "\n" + text
            else:
                chunks.append({"text": text, "page": buf.page or 0, "section": buf.section,
                               "section_path": list(buf.section_path)})
        buf.reset()
        if keep_overlap and text:
            tail = _tail_for_overlap(text, overlap_chars)
            if tail:
                buf.lines = [tail]
                buf.size = len(tail) + 1
                buf.page, buf.section = old_page, old_section
                buf.section_path = old_path

    def update_section(line):
        nonlocal section, section_path
        title = line.lstrip("# ")[:160]
        if line.lstrip().startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 6)
        else:
            lowered = title.lower()
            level = 1 if lowered.startswith(("глава", "приложение")) else 2
        section_path = section_path[:max(level - 1, 0)]
        while len(section_path) < level - 1:
            section_path.append("")
        section_path.append(title)
        section_path = [item for item in section_path if item]
        section = title

    for page, text in pages:
        for raw in text.splitlines():
            line = " ".join(raw.split())
            if not line:
                continue
            if HEADING_RE.match(line):
                if buf.size >= min_chars:      # короткие статьи не дробим на микро-фрагменты
                    flush()
                    update_section(line)
                elif buf.size == 0:
                    update_section(line)
            elif POINT_RE.match(line) and buf.size >= min_chars:
                flush()
            for piece in split_long(line, max_chars):
                if buf.size + len(piece) > max_chars and buf.size > 0:
                    # Не оставляем заголовок/короткое введение отдельным микрочанком:
                    # первый большой абзац можно присоединить с небольшим превышением лимита.
                    if not (buf.size < min_chars and buf.size + len(piece) <= max_chars * 1.3):
                        flush(keep_overlap=True)
                if buf.page is None:
                    buf.page, buf.section = page, section
                    buf.section_path = list(section_path)
                buf.lines.append(piece)
                buf.size += len(piece) + 1
    flush()
    return chunks
