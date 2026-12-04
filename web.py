"""Локальный веб-интерфейс Document RAG: загрузка, индексация, чат и источники."""
import base64
import binascii
import io
import json
import mimetypes
import os
import re
import threading
import time
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import config
from ingest import build_index
from quiz_export import build_quiz_docx
from rag import Searcher, ask
from pipeline_control import PipelineCancelled, PipelineControl

SEARCHER = None
STATE_LOCK = threading.RLock()
LAST_ERROR = ""
ACTIVE_REQUESTS = {}


def validate_uploaded_content(filename, content):
    """Check container signatures and bounded Office ZIP metadata before saving."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        if content[:1024].find(b"%PDF-") < 0:
            raise ValueError("Содержимое файла не похоже на PDF")
        return
    signatures = {
        ".png": lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"),
        ".jpg": lambda data: data.startswith(b"\xff\xd8\xff"),
        ".jpeg": lambda data: data.startswith(b"\xff\xd8\xff"),
        ".tif": lambda data: data.startswith((b"II*\x00", b"MM\x00*")),
        ".tiff": lambda data: data.startswith((b"II*\x00", b"MM\x00*")),
        ".bmp": lambda data: data.startswith(b"BM"),
        ".webp": lambda data: len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP",
    }
    if suffix in signatures:
        if not signatures[suffix](content):
            raise ValueError("Сигнатура изображения не соответствует расширению файла")
        return
    if suffix in {".docx", ".xlsx"}:
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                entries = archive.infolist()
        except (zipfile.BadZipFile, OSError) as error:
            raise ValueError("DOCX/XLSX должен быть корректным ZIP-контейнером") from error
        if len(entries) > 10000:
            raise ValueError("В архиве слишком много элементов")
        total_size = 0
        names = set()
        for entry in entries:
            name = entry.filename.replace("\\", "/")
            parts = name.split("/")
            if name.startswith("/") or any(part == ".." for part in parts):
                raise ValueError("В архиве обнаружен недопустимый путь")
            if entry.flag_bits & 0x1:
                raise ValueError("Зашифрованные офисные архивы не поддерживаются")
            total_size += entry.file_size
            if total_size > 512 * 1024 * 1024:
                raise ValueError("Распакованный размер архива превышает лимит 512 МБ")
            if entry.file_size > 1024 * 1024 and entry.file_size / max(entry.compress_size, 1) > 2000:
                raise ValueError("Подозрительная степень сжатия файла в архиве")
            if name in names:
                raise ValueError("В архиве обнаружены повторяющиеся имена элементов")
            names.add(name)
        required = {"[Content_Types].xml",
                    "word/document.xml" if suffix == ".docx" else "xl/workbook.xml"}
        if not required.issubset(names):
            raise ValueError(f"Содержимое не похоже на {suffix[1:].upper()}")
        return
    if b"\x00" in content[:8192]:
        raise ValueError("Бинарные данные нельзя загружать как текстовый документ")


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Локальный помощник по документам</title>
<style>
:root{--canvas:#d9dddb;--surface:#f4f5f2;--surface-2:#e8ebe7;--ink:#172127;--muted:#5d676b;--line:#9fa8a5;--line-dark:#6f7978;--navy:#18272e;--navy-2:#101b20;--olive:#56614d;--olive-dark:#404a39;--brass:#93886b;--danger:#873d38;--success:#3f6849}
*{box-sizing:border-box}html{background:var(--canvas)}body{margin:0;background:var(--canvas);color:var(--ink);font:14px/1.52 Arial,"Segoe UI",sans-serif}
.app{display:grid;grid-template-columns:304px minmax(0,1000px);min-height:100vh;margin:0 auto;max-width:1304px;border-left:1px solid #bcc2bf;border-right:1px solid #bcc2bf;background:var(--surface)}
.side{position:sticky;top:0;height:100vh;overflow:auto;padding:20px 18px;background:var(--navy);color:#edf0ed;border-right:3px solid var(--brass)}
.identity{display:grid;grid-template-columns:44px 1fr;gap:11px;align-items:center;padding:0 0 18px;border-bottom:1px solid #ffffff38}.mark{width:44px;height:44px;display:grid;place-items:center;border:1px solid var(--brass);color:#ded6bf;font:700 13px/1 Consolas,monospace;letter-spacing:2px}.kicker,.section-title,.eyebrow{font:700 10px/1.35 Consolas,"Courier New",monospace;letter-spacing:1.25px;text-transform:uppercase}.kicker{margin-bottom:4px;color:#b9bfbc}.brand{font-size:16px;font-weight:700;letter-spacing:.7px}.sub{margin-top:2px;color:#adb6b7;font-size:11px}.meta{color:var(--muted);font-size:12px}.side .meta{color:#afb8b9}.section-title{margin-bottom:10px;color:#d0c6a9}
.main{min-width:0;padding:24px 28px 138px;background:var(--surface)}.card{margin-top:14px;padding:13px;border:1px solid #ffffff2e;background:#ffffff08}.card b{font-size:13px;letter-spacing:.1px}
button,.upload{display:inline-block;padding:9px 13px;border:1px solid #727d6b;border-radius:0;background:var(--olive);color:#fff;font:700 12px/1.35 Arial,"Segoe UI",sans-serif;letter-spacing:.2px;text-align:center;cursor:pointer;box-shadow:none}button:hover,.upload:hover{background:#626e58}button:focus-visible,.upload:focus-visible,textarea:focus-visible,summary:focus-visible{outline:2px solid #a69b78;outline-offset:2px}button:disabled{opacity:.55;cursor:wait}.secondary{background:transparent;color:#e4e8e5;border-color:#68757a}.secondary:hover{background:#ffffff12}
input[type=file]{display:none}.docs{display:grid;gap:0;margin-top:10px;border-top:1px solid #ffffff1c}.doc{display:flex;gap:8px;align-items:flex-start;padding:8px 3px;border-bottom:1px solid #ffffff1c;overflow-wrap:anywhere}.doc:hover{background:#ffffff08}.doc input{margin-top:3px;accent-color:#a99d7a}.empty{display:block;padding:9px 2px;color:#aeb7b8}
.status{margin-top:14px;padding:10px 11px;border:1px solid #66786e;background:#1c352c;color:#cfe0d3;font:12px/1.45 Consolas,monospace}.status:before{content:"СОСТОЯНИЕ СИСТЕМЫ";display:block;margin-bottom:4px;color:#94a69b;font-size:9px;letter-spacing:1.1px}.status.bad{border-color:#875a55;background:#3b2625;color:#f0d5d2}.classification{margin-top:16px;padding-top:12px;border-top:1px solid #ffffff2c;color:#9ea8aa;font:9px/1.65 Consolas,monospace;letter-spacing:.9px}
.hero{display:flex;justify-content:space-between;gap:24px;margin:0 0 20px;padding:0 0 19px;border-bottom:2px solid var(--navy)}.hero h1{margin:4px 0 6px;font-size:23px;line-height:1.25;letter-spacing:.1px}.hero p{max-width:680px;margin:0;color:#596468}.eyebrow{color:var(--olive-dark)}.mode{align-self:flex-start;white-space:nowrap;padding:6px 8px;border:1px solid var(--line-dark);background:transparent;color:#3f4c50;font:700 9px/1 Consolas,monospace;letter-spacing:1px}
.chat{display:grid;gap:12px}.msg{width:100%;max-width:none;padding:14px 16px;border:1px solid var(--line);border-left-width:4px;border-radius:0;box-shadow:none;position:relative}.msg:before{display:block;margin:-14px -16px 12px;padding:7px 12px;border-bottom:1px solid #b8bfbc;background:#e3e6e2;color:#566064;font:700 9px/1 Consolas,monospace;letter-spacing:1.15px}.user{justify-self:stretch;border-left-color:var(--olive);background:#edf0eb;color:var(--ink)}.user:before{content:"ЗАПРОС ОПЕРАТОРА"}.assistant{justify-self:stretch;border-left-color:var(--navy);background:#f8f8f5}.assistant:before{content:"РЕЗУЛЬТАТ ОБРАБОТКИ"}.answer pre{padding:12px 13px;border:1px solid #35454c;border-left:4px solid var(--brass);border-radius:0;background:var(--navy-2);color:#edf0ee;overflow:auto;white-space:pre-wrap}.answer code{font:13px/1.55 Consolas,"Courier New",monospace}.answer strong{font-weight:700}
.answer h2{margin:0 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line);font-size:19px;line-height:1.3}.answer h3{margin:18px 0 8px;color:#344248;font-size:13px;line-height:1.35;letter-spacing:.45px;text-transform:uppercase}.direct-answer{margin-bottom:12px;padding:10px 12px;border-left:4px solid var(--olive);background:#e8ece6;font-size:15px;line-height:1.55}.answer-list{margin:7px 0 0;padding-left:22px}.answer-list li{padding:3px 0 5px}.answer-paragraph{margin:7px 0 11px}.cite{color:#4d5b46;font:700 11px/1 Consolas,monospace;white-space:nowrap}.evidence-table{width:100%;margin:8px 0 12px;border-collapse:collapse;font-size:13px}.evidence-table th{background:#dfe3de;text-align:left}.evidence-table th,.evidence-table td{padding:7px 9px;border:1px solid #aeb6b1;vertical-align:top}.warning-box,.missing-box{margin:8px 0;padding:9px 11px;border-left:4px solid}.warning-box{border-color:#8f7849;background:#f1eadb}.missing-box{border-color:#788486;background:#e9ecea;color:#4e595d}
.quiz-head{display:flex;justify-content:space-between;gap:15px;align-items:flex-start;margin-bottom:12px;padding-bottom:10px;border-bottom:1px solid var(--line)}.quiz-head h2{margin:0;padding:0;border:0}.quiz-count{padding:5px 8px;border:1px solid #aab2ad;background:#e2e6df;white-space:nowrap;font:700 9px/1 Consolas,monospace;letter-spacing:.5px}.quiz-instructions{margin-bottom:14px;color:#586367}.quiz-question{margin:10px 0;padding:12px 13px;border:1px solid #bcc3bf;border-left:4px solid var(--olive);background:#f1f3ef}.quiz-question.correct{border-left-color:var(--success);background:#eaf2eb}.quiz-question.wrong{border-left-color:var(--danger);background:#f5eae9}.quiz-question h3{margin:0 0 9px;color:var(--ink);font-size:14px;letter-spacing:0;text-transform:none}.quiz-option{display:flex;gap:9px;align-items:flex-start;margin:4px 0;padding:7px 9px;border:1px solid #c9ceca;background:#fafbf8;cursor:pointer}.quiz-option:hover{border-color:#7d8981}.quiz-option input{margin-top:3px;accent-color:var(--olive)}.quiz-option.is-correct{border-color:#5d7d64;background:#e1ece3;font-weight:700}.quiz-option.is-wrong{border-color:#9d625e;background:#f1dcda}.quiz-explanation{display:none;margin-top:9px;padding:9px 10px;border-left:3px solid var(--brass);background:#e5e9e4}.quiz-question.graded .quiz-explanation{display:block}.quiz-actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}.quiz-result{width:100%;font-size:14px;font-weight:700}.quiz-actions button{background:var(--navy);border-color:#35484f}.quiz-actions .export-button{border-color:#737e7c;background:transparent;color:#26363c}.quiz-actions .export-button:hover{background:#e2e6e2}
.sources{margin-top:15px;padding-top:7px;border-top:1px solid var(--line)}.sources summary{display:flex;align-items:center;gap:8px;padding:5px 1px;list-style:none;color:#344248;font-size:10px;font-weight:700;letter-spacing:.75px;text-transform:uppercase;cursor:pointer;user-select:none}.sources summary::-webkit-details-marker{display:none}.sources summary:before{content:"▶";display:inline-block;color:var(--olive);font:9px/1 Consolas,monospace}.sources[open] summary:before{content:"▼"}.sources summary:hover{color:var(--olive-dark)}.sources-body{padding-top:2px}.source{margin:7px 0;padding:9px 10px;border:1px solid #bcc3bf;border-left:3px solid var(--olive);background:#e8ebe7}.source a{color:#25383f;font-weight:700;text-decoration:none}.source a:hover{text-decoration:underline}.excerpt{max-height:120px;margin-top:5px;color:#4a565a;white-space:pre-wrap;overflow:hidden}
 .composer{position:fixed;bottom:0;display:flex;gap:9px;width:min(1000px,calc(100vw - 304px));padding:14px 28px 17px;border-top:2px solid var(--navy);background:#eef0ed}.composer textarea{flex:1;min-height:52px;max-height:150px;padding:12px 13px;border:1px solid #7e8988;border-left:4px solid var(--olive);border-radius:0;background:#fff;color:var(--ink);font:14px/1.4 Arial,"Segoe UI",sans-serif;resize:none;box-shadow:none}.composer textarea:focus{outline:2px solid #87917b66;outline-offset:1px}.composer select{align-self:stretch;max-width:130px;padding:6px;border:1px solid #7e8988;background:#fff;color:var(--ink)}.composer button{min-width:152px;background:var(--navy);border-color:#31444b}.composer button:hover{background:#24383f}.spinner{color:var(--muted)}
@media(max-width:760px){.app{display:block;border:0}.side{position:static;height:auto;border-right:0;border-bottom:3px solid var(--brass)}.main{padding:18px 13px 132px}.composer{width:100%;padding:12px 13px 15px}.hero{display:block}.mode{display:inline-block;margin-top:12px}.msg{padding:13px}.msg:before{margin:-13px -13px 11px}.quiz-head{display:block}.quiz-count{display:inline-block;margin-top:7px}}
.inspector{position:fixed;right:0;top:0;width:45vw;height:100vh;overflow:auto;padding:16px;background:var(--surface);border-left:3px solid var(--brass);z-index:5}.inspector[hidden]{display:none}.inspector iframe{width:100%;height:65vh;border:1px solid var(--line)}.inspector img{max-width:100%;height:auto}.inspector pre{white-space:pre-wrap;overflow-wrap:anywhere}.evidence-open .app{margin:0 45vw 0 0;grid-template-columns:180px minmax(0,1fr)}.evidence-open .composer{left:180px;right:45vw;width:auto;flex-wrap:wrap}.composer button{min-width:80px}.composer textarea{min-width:120px}.evidence-open .main{padding:18px 14px 180px}@media(max-width:900px){.inspector{width:100vw}.evidence-open .app{margin:0}.evidence-open .composer{left:0;right:0}}
[data-theme="dark"]{--canvas:#151a20;--surface:#222a32;--surface-2:#29333d;--ink:#edf1f4;--muted:#b7c2cb;--line:#667887;--navy:#172127;--olive:#758765}
[data-theme="dark"] .main,[data-theme="dark"] .inspector,[data-theme="dark"] .assistant{background:#222a32;color:#edf1f4}
[data-theme="dark"] .user,[data-theme="dark"] .source,[data-theme="dark"] .composer,[data-theme="dark"] .evidence-table th,[data-theme="dark"] .quiz-question{background:#2c3740;color:#edf1f4}
[data-theme="dark"] .msg:before,[data-theme="dark"] .direct-answer,[data-theme="dark"] .missing-box{background:#33414c;color:#edf1f4}
[data-theme="dark"] .source a,[data-theme="dark"] .excerpt,[data-theme="dark"] .hero p,[data-theme="dark"] .answer h3,[data-theme="dark"] .cite{color:#d8e6e9}
[data-theme="dark"] .warning-box{background:#514735;color:#fff4d8}
[data-theme="dark"] .quiz-option,[data-theme="dark"] .quiz-explanation{background:#2c3740;color:#edf1f4}
[data-theme="dark"] .quiz-question.correct,[data-theme="dark"] .quiz-option.is-correct{background:#23443a;color:#edf1f4}
[data-theme="dark"] .quiz-question.wrong,[data-theme="dark"] .quiz-option.is-wrong{background:#513332;color:#edf1f4}
[data-theme="dark"] input,[data-theme="dark"] select,[data-theme="dark"] textarea{background:#172127;color:#edf1f4}
.side input[type="search"],.side select{width:100%;margin:8px 0;padding:7px}.side .card button{margin:3px;padding:6px}.partial-block h2:empty{display:none}
</style></head><body>
<div class="app"><aside class="side">
  <div class="identity"><div class="mark">ДМ</div><div><div class="kicker">Локальный контур</div><div class="brand">РАБОТА С ДОКУМЕНТАМИ</div><div class="sub">Информационно-справочный модуль</div></div></div>
  <div class="card"><div class="section-title">01 / Приём материалов</div><label class="upload" for="files">Добавить документы</label><input id="files" type="file" multiple accept=".pdf,.docx,.xlsx,.txt,.md,.csv,.json,.log,.rst,.html,.htm,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp"><div id="uploadState" class="meta" style="margin-top:9px"></div></div>
  <div class="card"><div class="section-title">02 / Область поиска</div><b>Материалы в работе</b><div class="meta">Снимите отметку, чтобы исключить документ из запроса.</div><div id="docs" class="docs"><span class="empty">Получение перечня…</span></div><button id="reindex" class="secondary" style="margin-top:12px;width:100%">Обновить индекс</button></div>
  <div class="card"><div class="section-title">03 / Контроль знаний</div><div class="meta">Сформировать проверочный тест по отмеченным материалам.</div><button id="quizQuick" class="secondary" style="margin-top:10px;width:100%">Подготовить тест</button></div>
  <div id="status" class="status">Проверка состояния…</div>
  <div id="hardwareStatus" class="card" aria-live="polite">Аппаратный профиль определяется при первом запросе.</div>
  <div class="classification">ЛОКАЛЬНАЯ ОБРАБОТКА<br>ВНЕШНЯЯ ПЕРЕДАЧА ДАННЫХ ОТКЛЮЧЕНА</div>
</aside><main class="main">
  <div class="hero"><div><div class="eyebrow">Раздел 01 / Документальные запросы</div><h1>Поиск и проверка по документам</h1><p>Ответы, инструкции и контрольные задания формируются по материалам локального архива.</p></div><div class="mode">РАБОЧЕЕ МЕСТО 01</div></div>
  <div id="chat" class="chat"><div class="msg assistant">Система готова. Выберите материалы в левой панели и введите запрос.</div></div>
   <div class="composer"><select id="queryMode" aria-label="Режим поиска"><option value="AUTO">AUTO</option><option value="FAST">FAST</option><option value="BALANCED">BALANCED</option><option value="DEEP">DEEP</option></select><textarea id="question" placeholder="Введите запрос или поручение по выбранным документам"></textarea><button id="send">Выполнить запрос</button><button id="cancel" disabled>Отменить</button></div>
</main></div>
<aside id="evidencePanel" class="inspector" hidden aria-label="Документальное основание"><button id="closeEvidence">Закрыть</button><div id="evidenceContent"></div></aside>
<script>
const $=s=>document.querySelector(s), chat=$('#chat'), history=[], quizStore={};let quizSeq=0;
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function inlineMD(s){return esc(s).replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/\[(\d+)\]/g,'<span class="cite">[$1]</span>')}
function fmt(text){const lines=String(text).split(/\r?\n/);let out='',list='';const close=()=>{if(list){out+=`</${list}>`;list=''}};for(let i=0;i<lines.length;){let line=lines[i],trim=line.trim();if(trim.startsWith('```')){close();const code=[];i++;while(i<lines.length&&!lines[i].trim().startsWith('```'))code.push(lines[i++]);if(i<lines.length)i++;out+=`<pre><code>${esc(code.join('\n'))}</code></pre>`;continue}if(trim.startsWith('|')&&i+1<lines.length&&/^-?[| :]+-/.test(lines[i+1].trim())){close();const row=s=>s.trim().replace(/^\||\|$/g,'').split('|').map(x=>x.trim());const head=row(line);i+=2;const rows=[];while(i<lines.length&&lines[i].trim().startsWith('|'))rows.push(row(lines[i++]));out+=`<table class="evidence-table"><thead><tr>${head.map(x=>`<th>${inlineMD(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${inlineMD(x)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;continue}if(trim.startsWith('### ')){close();out+=`<h3>${inlineMD(trim.slice(4))}</h3>`;i++;continue}if(trim.startsWith('## ')){close();out+=`<h2>${inlineMD(trim.slice(3))}</h2>`;i++;continue}const ordered=trim.match(/^\d+\.\s+(.+)/),bullet=trim.match(/^[-*]\s+(.+)/);if(ordered||bullet){const tag=ordered?'ol':'ul';if(list!==tag){close();list=tag;out+=`<${tag} class="answer-list">`}out+=`<li>${inlineMD((ordered||bullet)[1])}</li>`;i++;continue}if(trim.startsWith('>')){close();out+=`<div class="warning-box">${inlineMD(trim.slice(1).trim())}</div>`;i++;continue}if(!trim){close();i++;continue}close();out+=`<p>${inlineMD(trim)}</p>`;i++}close();return out}
function cites(ids){return (ids||[]).map(i=>`<span class="cite">[${Number(i)}]</span>`).join('')}
function itemHTML(item){const commands=(item.commands||[]).length?`<pre><code>${esc(item.commands.join('\n'))}</code></pre>`:'';return `${esc(item.text)} ${cites(item.source_ids)}${commands}`}
function structuredHTML(a){let out=`<h2>${esc(a.title||'Ответ по документам')}</h2><div class="direct-answer">${esc(a.direct_answer?.text||'')} ${cites(a.direct_answer?.source_ids)}</div>`;if(a.applicability?.length){out+='<h3>Применимость</h3><ul class="answer-list">'+a.applicability.map(x=>`<li>${itemHTML(x)}</li>`).join('')+'</ul>'}for(const s of a.sections||[]){out+=`<h3>${esc(s.heading)}</h3>`;if(s.style==='paragraphs'){out+=s.items.map(x=>`<div class="answer-paragraph">${itemHTML(x)}</div>`).join('')}else{const tag=s.style==='steps'?'ol':'ul';out+=`<${tag} class="answer-list">`+s.items.map(x=>`<li>${itemHTML(x)}</li>`).join('')+`</${tag}>`}}for(const t of a.tables||[]){out+=`<h3>${esc(t.heading)}</h3><table class="evidence-table"><thead><tr>${t.columns.map(x=>`<th>${esc(x)}</th>`).join('')}</tr></thead><tbody>${t.rows.map(row=>`<tr>${row.map(x=>`<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table>${cites(t.source_ids)}`}if(a.warnings?.length){out+='<h3>Важно</h3>'+a.warnings.map(x=>`<div class="warning-box">${itemHTML(x)}</div>`).join('')}if(a.missing_information?.length){out+='<h3>В документах не уточняется</h3><div class="missing-box"><ul class="answer-list">'+a.missing_information.map(x=>`<li>${esc(x)}</li>`).join('')+'</ul></div>'}return out}
function renderQuiz(quiz){const id='quiz-'+(++quizSeq);quizStore[id]=quiz;const countLabel=quiz.generated_count===quiz.requested_count?`${quiz.questions.length} ВОПРОСОВ`:`${quiz.questions.length} ИЗ ${quiz.requested_count} ВОПРОСОВ`;let out=`<div class="quiz" id="${id}"><div class="quiz-head"><h2>${esc(quiz.title)}</h2><span class="quiz-count">${countLabel}</span></div><div class="quiz-instructions">${esc(quiz.instructions)}</div>`;quiz.questions.forEach((q,qi)=>{out+=`<section class="quiz-question" data-question="${qi}"><h3>${qi+1}. ${esc(q.question)}</h3>`;q.options.forEach((option,oi)=>{const input=`${id}-q${qi}-o${oi}`;out+=`<label class="quiz-option" data-option="${oi}" for="${input}"><input type="radio" id="${input}" name="${id}-q${qi}" value="${oi}"><span>${esc(option)}</span></label>`});out+=`<div class="quiz-explanation"><b>Пояснение:</b> ${esc(q.explanation)} ${cites(q.source_ids)}</div></section>`});out+=`<div class="quiz-actions"><button type="button" onclick="gradeQuiz('${id}')">Проверить ответы</button><button type="button" class="export-button" onclick="downloadQuiz('${id}',false,this)">Скачать без ответов</button><button type="button" class="export-button" onclick="downloadQuiz('${id}',true,this)">Скачать с ответами</button><span class="quiz-result" aria-live="polite"></span></div></div>`;return out}
function gradeQuiz(id){const quiz=quizStore[id],root=document.getElementById(id);if(!quiz||!root)return;let score=0,answered=0;quiz.questions.forEach((q,qi)=>{const box=root.querySelector(`[data-question="${qi}"]`),chosen=box.querySelector('input:checked');box.classList.add('graded');box.querySelectorAll('input').forEach(x=>x.disabled=true);box.querySelector(`[data-option="${q.correct_index}"]`).classList.add('is-correct');if(chosen){answered++;const value=Number(chosen.value);if(value===q.correct_index){score++;box.classList.add('correct')}else{box.classList.add('wrong');box.querySelector(`[data-option="${value}"]`).classList.add('is-wrong')}}else{box.classList.add('wrong')}});const percent=Math.round(score/quiz.questions.length*100);root.querySelector('.quiz-result').textContent=`Результат: ${score} из ${quiz.questions.length} (${percent}%)${answered<quiz.questions.length?' · без ответа: '+(quiz.questions.length-answered):''}`;const button=root.querySelector('.quiz-actions button');button.disabled=true;button.textContent='Проверено'}
async function downloadQuiz(id,withAnswers,button){const quiz=quizStore[id];if(!quiz)return;const old=button.textContent;button.disabled=true;button.textContent='Подготовка DOCX…';try{const response=await fetch('/api/quiz/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({quiz,with_answers:withAnswers})});if(!response.ok){let message=`HTTP ${response.status}`;try{message=(await response.json()).error||message}catch{}throw new Error(message)}const blob=await response.blob(),link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=withAnswers?'Тест_с_ответами.docx':'Тест_без_ответов.docx';document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),1000)}catch(error){alert(`Не удалось скачать тест: ${error.message}`)}finally{button.disabled=false;button.textContent=old}}
function addMsg(kind,html){const d=document.createElement('div');d.className='msg '+kind;d.innerHTML=html;chat.appendChild(d);d.scrollIntoView({behavior:'smooth',block:'end'});return d}
let activeStream=null;
function showHardware(runtime,profile){const element=$('#hardwareStatus');if(!element)return;const report=runtime?.last_execution||runtime;const plan=report?.plan;const parts=[`Профиль: ${plan?.profile||profile?.name||'AUTO'}`];if(plan){parts.push(`Модель: ${plan.model}`,`Backend: ${report.actual_backend||plan.backend+' (попытка)'}`,`Контекст: ${plan.num_ctx}; потоки: ${plan.num_thread}`);if(plan.estimated_memory_mb)parts.push(`Оценка памяти модели: ${plan.estimated_memory_mb} МБ`);if(report.served_from_answer_cache)parts.push('Ответ из кэша, новая генерация не запускалась')}if(runtime?.cpu_fallback_active)parts.push('GPU fallback: CPU до перезапуска');if(report?.error)parts.push(report.error);element.textContent=parts.join(' · ')}
$('#question').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&$('#send').disabled){event.preventDefault();event.stopImmediatePropagation()}},true);
$('#closeEvidence').onclick=()=>{$('#evidencePanel').hidden=true;document.body.classList.remove('evidence-open');$('#evidenceContent').replaceChildren()};
document.addEventListener('click',async event=>{
 const anchor=event.target.closest('.source a');if(!anchor)return;
 const message=anchor.closest('.msg'),index=Number(anchor.textContent.match(/^\[(\d+)\]/)?.[1])-1,hit=message?._evidenceResult?.hits?.[index];
 if(!hit)return;event.preventDefault();$('#evidencePanel').hidden=false;document.body.classList.add('evidence-open');const content=$('#evidenceContent');content.textContent='Проверка оригинала…';
 try{
  const data=await api('/api/evidence?id='+encodeURIComponent(hit.id)+'&snapshot='+encodeURIComponent(message._evidenceResult.index_snapshot||''));
  content.replaceChildren();const title=document.createElement('h2');title.textContent=data.source;content.append(title);
  const meta=document.createElement('p');meta.textContent=`Страница ${data.page} · ${data.section} · SHA-256: ${data.document_hash||'не записан'}`;content.append(meta);
  const quote=document.createElement('pre');quote.textContent=data.quote;content.append(quote);
  if(!data.original_matches_index){const warning=document.createElement('p');warning.textContent='Оригинал отсутствует, изменён или не имеет хеша в индексе. Выполните переиндексацию.';content.append(warning);return}
  const link=document.createElement('a');link.href=data.original_url;link.target='_blank';link.rel='noopener';link.textContent='Открыть оригинал';content.append(link);
   if(data.kind==='pdf'&&!(window.renderEvidenceExtras&&data.page_geometry)){const frame=document.createElement('iframe');frame.title='Оригинальная страница PDF';frame.src=data.original_url+'#page='+Number(data.page||1);content.append(frame)}
   else if(data.kind==='image'){const image=document.createElement('img');image.alt='Оригинал '+data.source;image.src=data.original_url;content.append(image)}
   if(window.renderEvidenceExtras)window.renderEvidenceExtras(content,data,hit.id,message._evidenceResult.index_snapshot||'');
 }catch(error){content.textContent=error.message}
});
async function streamAsk(body){
 const request_id=crypto.randomUUID(),controller=new AbortController();
 activeStream={request_id,controller};$('#cancel').disabled=false;
  const labels={analysis:'Анализ запроса',retrieval:'Поиск оснований',extractive_verification:'Проверка точной цитаты',retrieval_escalation:'Расширенный поиск',evidence_extraction:'Извлечение доказательств',composition_verification:'Построение и проверка ответа',visualization:'Подготовка представления',complete:'Завершение',learning_plan:'Подготовка учебного плана',quiz:'Подготовка теста',generation:'Генерация'};
 Object.assign(labels,{retrieval_missing_evidence:'Поиск недостающих оснований',evidence_reverification:'Повторная проверка',answer_assembled:'Ответ собран',display_verification:'Проверка отображаемых утверждений'});
 try{
  const response=await fetch('/api/ask/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...body,request_id}),signal:controller.signal});
  if(!response.ok){const error=await response.json();throw new Error(error.error||`HTTP ${response.status}`)}
  const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',result=null;
   function consume(line){if(!line.trim())return;const event=JSON.parse(line);if(event.type==='stage'){const spinners=document.querySelectorAll('.spinner');if(spinners.length)spinners[spinners.length-1].textContent=labels[event.stage]||event.stage}else if(event.type==='block'){const spinners=document.querySelectorAll('.spinner');if(spinners.length){const block=document.createElement('div');block.className='partial-block';block.innerHTML=event.html;spinners[spinners.length-1].before(block)}}else if(event.type==='result'){result=event.result;if(result.runtime)showHardware(result.runtime);const spinners=document.querySelectorAll('.spinner');if(spinners.length)spinners[spinners.length-1].closest('.msg')._evidenceResult=result}else if(event.type==='error'||event.type==='cancelled'){throw new Error(event.error)}}
  try{while(true){const {done,value}=await reader.read();buffer+=decoder.decode(value,{stream:!done});let split;while((split=buffer.indexOf('\n'))>=0){consume(buffer.slice(0,split));buffer=buffer.slice(split+1)}if(done)break}consume(buffer)}finally{reader.releaseLock()}
   if(!result)throw new Error('Поток завершился без проверенного результата');document.dispatchEvent(new CustomEvent('rag:answer',{detail:{request:body,result}}));return result;
 }catch(error){if(error.name==='AbortError')throw new Error('Запрос отменён');throw error}
 finally{activeStream=null;$('#cancel').disabled=true}
}
$('#cancel').onclick=async()=>{if(!activeStream)return;const current=activeStream;$('#cancel').disabled=true;try{await fetch('/api/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({request_id:current.request_id})})}finally{current.controller.abort()}};
async function api(path,body){if(path==='/api/ask')return streamAsk(body);const r=await fetch(path,{method:body?'POST':'GET',headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});let data={};try{data=await r.json()}catch{}if(!r.ok)throw new Error(data.error||`HTTP ${r.status}`);if(path==='/api/status')showHardware(data.hardware_runtime,data.hardware_profile);return data}
function selectedSources(){return [...document.querySelectorAll('.doc input:checked')].map(x=>x.value)}
async function loadStatus(){try{const s=await api('/api/status');$('#status').className='status'+(s.error?' bad':'');$('#status').textContent=s.error||`${s.documents.filter(x=>x.indexed).length} док. · ${s.chunks} фрагм. · ${s.mode}${s.reranker?' + rerank':''}${s.hierarchical?' + hierarchy':''} · ${s.model}`;const box=$('#docs');box.innerHTML=s.documents.length?'':'<span class="empty">Документов пока нет</span>';for(const d of s.documents){const label=document.createElement('label');label.className='doc';label.innerHTML=`<input type="checkbox" ${d.indexed?'checked':'disabled'} value="${esc(d.name)}"><span>${esc(d.name)} <small class="meta">${Math.ceil(d.size/1024)} КБ${d.indexed?'':' · не проиндексирован'}</small></span>`;box.appendChild(label)}}catch(e){$('#status').className='status bad';$('#status').textContent=e.message}}
function fileData(file){return new Promise((ok,bad)=>{const r=new FileReader();r.onload=()=>ok(String(r.result).split(',')[1]);r.onerror=bad;r.readAsDataURL(file)})}
$('#files').addEventListener('change',async e=>{const files=[...e.target.files];if(!files.length)return;for(let i=0;i<files.length;i++){const f=files[i];$('#uploadState').textContent=`Приём ${i+1}/${files.length}: ${f.name}`;try{await api('/api/upload',{name:f.name,data:await fileData(f)})}catch(err){$('#uploadState').textContent=`Ошибка · ${f.name}: ${err.message}`;await loadStatus();return}}$('#uploadState').textContent='Материалы приняты. Индекс актуализирован.';e.target.value='';await loadStatus()});
$('#reindex').onclick=async()=>{const b=$('#reindex');b.disabled=true;b.textContent='Формирование индекса…';try{await api('/api/reindex',{});await loadStatus()}catch(e){alert(e.message)}finally{b.disabled=false;b.textContent='Обновить индекс'}};
 async function send(){const q=$('#question').value.trim();if(!q)return;const sources=selectedSources();if(!sources.length){alert('Выберите хотя бы один документ слева');return}const b=$('#send');b.disabled=true;$('#question').value='';addMsg('user',esc(q));const wait=addMsg('assistant','<span class="spinner">Выполняется поиск, проверка оснований и формирование материала…</span>');try{const prior=history.slice(-6);const res=await api('/api/ask',{question:q,history:prior,sources,mode:$('#queryMode').value});const rendered=res.quiz?renderQuiz(res.quiz):(res.visual_html|| (res.structured?structuredHTML(res.structured):fmt(res.answer)));const used=new Set(res.used_source_ids||[]);const visible=res.hits.map((h,i)=>({h,i:i+1})).filter(x=>!used.size||used.has(x.i));let src='';if(visible.length){src='<details class="sources"><summary>Документальные основания</summary><div class="sources-body">'+visible.map(({h,i})=>{const m=h.meta,href='/doc/'+encodeURIComponent(m.source);return `<div class="source"><a target="_blank" href="${href}${m.source.toLowerCase().endsWith('.pdf')?'#page='+m.page:''}">[${i}] ${esc(m.source)}</a>${m.page?' · стр. '+m.page:''}${m.section?' · '+esc(m.section):''}<div class="excerpt">${esc(h.text.slice(0,380))}</div></div>`}).join('')+'</div></details>'}const notice=res.notice?`<div class="warning-box">${esc(res.notice)}</div>`:'';wait.innerHTML=`<div class="answer">${rendered}</div>${notice}${src}<div class="meta">Режим ${esc(res.query_plan?.mode||'—')} · поиск ${(res.t_retrieve*1000).toFixed(0)} мс · формирование ${(res.t_llm).toFixed(1)} с</div>`;history.push({role:'user',content:q},{role:'assistant',content:res.answer})}catch(e){wait.innerHTML=`<span style="color:var(--danger)">${esc(e.message)}</span>`}finally{b.disabled=false;wait.scrollIntoView({behavior:'smooth',block:'end'})}}
$('#quizQuick').onclick=()=>{$('#question').value='Создай тест из 8 вопросов по выбранным материалам';$('#question').focus()};$('#send').onclick=send;$('#question').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});loadStatus();
</script><script src="/static/ui_store.js" defer></script><script src="/static/ui.js" defer></script></body></html>"""


def _documents():
    if not config.DOCS_DIR.exists():
        return []
    out = []
    for p in sorted(config.DOCS_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS:
            out.append({"name": str(p.relative_to(config.DOCS_DIR)).replace("\\", "/"),
                        "size": p.stat().st_size})
    return out


def _reload_index():
    global SEARCHER, LAST_ERROR
    result = build_index(progress=lambda _message: None)
    new_searcher = Searcher()
    with STATE_LOCK:
        SEARCHER = new_searcher
        LAST_ERROR = ""
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalDocumentRAG/2"

    def log_message(self, *_args):
        pass

    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, data):
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _download(self, body, filename):
        encoded_name = urllib.parse.quote(filename)
        self.send_response(200)
        self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{encoded_name}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self, max_bytes=None):
        limit = max_bytes or (config.UPLOAD_MAX_MB * 1024 * 1024 * 2 + 65536)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError as e:
            raise ValueError("Некорректный Content-Length") from e
        if size <= 0 or size > limit:
            raise ValueError("Запрос пуст или превышает допустимый размер")
        try:
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Ожидается JSON-объект")
            return data
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ValueError("Некорректный JSON") from e

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            return self._send(200, PAGE.encode("utf-8"))
        if u.path in {"/static/ui.js", "/static/ui_store.js"}:
            return self._send(200, (Path(__file__).parent / "static" / u.path.rsplit("/", 1)[-1]).read_bytes(), "application/javascript; charset=utf-8")
        if u.path in {"/api/evidence", "/api/evidence/page", "/api/evidence/asset"}:
            from evidence_inspector import inspect_evidence
            query = urllib.parse.parse_qs(u.query)
            with STATE_LOCK:
                searcher = SEARCHER
            if not searcher:
                return self._json(409, {"error": "Индекс не готов"})
            if query.get("snapshot", [""])[0] != searcher._corpus_cache_id:
                return self._json(409, {"error": "Индекс изменён: повторите запрос"})
            try:
                evidence = inspect_evidence(searcher, query.get("id", [""])[0], config.DOCS_DIR)
                if u.path == "/api/evidence":
                    return self._json(200, evidence)
                if not evidence["original_matches_index"]:
                    return self._json(409, {"error": "Оригинал изменён или отсутствует"})
                if u.path.endswith("/page"):
                    if evidence["kind"] != "pdf":
                        raise ValueError("Не PDF-документ")
                    from pdf_layout import render_page
                    return self._send(200, render_page(config.DOCS_DIR / evidence["source"], evidence["page"]), "image/png")
                identifier = query.get("asset", [""])[0]
                asset = next((value for value in evidence["assets"] if value["id"] == identifier), None)
                if not asset:
                    raise ValueError("Ресурс не принадлежит основанию")
                root = (config.INDEX_DIR / "assets").resolve()
                path = (root / asset["path"]).resolve()
                from check_offline import sha256_file
                if (root not in path.parents or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
                        or path.stat().st_size > 50 * 1024 * 1024 or sha256_file(path) != asset["sha256"]):
                    raise ValueError("Нарушена целостность ресурса")
                return self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/png")
            except (OSError, ValueError, RuntimeError) as error:
                return self._json(400, {"error": str(error)})
        if u.path == "/api/status":
            from reranker import reranker_cache_info
            from adaptive_runtime import runtime_status
            with STATE_LOCK:
                s = SEARCHER
                error = LAST_ERROR
            indexed_sources = {c["source"] for c in s.chunks} if s else set()
            documents = _documents()
            for item in documents:
                item["indexed"] = item["name"] in indexed_sources
            search_mode = s.mode if s else config.SEARCH_MODE
            try:
                hardware_profile = config.get_runtime_profile().to_dict()
            except Exception as e:
                hardware_profile = {"name": config.HARDWARE_PROFILE, "error": str(e)}
            return self._json(200, {"documents": documents, "indexed": bool(s),
                                    "chunks": len(s.chunks) if s else 0,
                                    "built": s.built if s else "", "mode": search_mode,
                                    "configured_mode": config.SEARCH_MODE,
                                    "retrieval_warning": s.startup_warning if s else "",
                                    "bm25_cache": s.score_cache_info() if s else {},
                                    "query_embedding_cache": s.query_embedding_cache_info() if s else {},
                                    "verified_answer_cache": s.answer_cache_info() if s else {},
                                    "reranker": config.RERANK_ENABLED,
                                    "reranker_cache": reranker_cache_info(),
                                    "hierarchical": config.HIERARCHICAL_RETRIEVAL,
                                    "hardware_profile": hardware_profile,
                                    "hardware_runtime": runtime_status(),
                                    "model": config.LLM_MODEL if config.USE_LLM else "LLM выключена",
                                    "error": error})
        if u.path.startswith("/doc/"):
            rel = urllib.parse.unquote(u.path[5:])
            p = (config.DOCS_DIR / rel).resolve()
            if config.DOCS_DIR.resolve() not in p.parents or not p.is_file():
                return self._send(404, "Файл не найден".encode("utf-8"), "text/plain; charset=utf-8")
            expected_hash = urllib.parse.parse_qs(u.query).get("sha256", [None])[0]
            if expected_hash:
                from check_offline import sha256_file
                if sha256_file(p) != expected_hash:
                    return self._json(409, {"error": "Оригинал изменился после индексации"})
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            if ctype not in {"application/pdf", "image/png", "image/jpeg", "image/webp", "image/bmp", "image/tiff"}:
                ctype = ("application/octet-stream" if p.suffix.lower() in {".docx", ".xlsx"}
                         else "text/plain; charset=utf-8")
            return self._send(200, p.read_bytes(), ctype)
        return self._json(404, {"error": "Маршрут не найден"})

    def do_POST(self):
        global LAST_ERROR
        u = urllib.parse.urlparse(self.path)
        try:
            if u.path == "/api/cancel":
                data = self._read_json(8192)
                with STATE_LOCK:
                    control = ACTIVE_REQUESTS.get(str(data.get("request_id", "")))
                    if control:
                        control.cancelled.set()
                return self._json(200, {"cancelled": bool(control)})

            if u.path in {"/api/ask", "/api/ask/stream"}:
                data = self._read_json(256 * 1024)
                question = str(data.get("question", "")).strip()
                if not question or len(question) > 4000:
                    raise ValueError("Вопрос пуст или слишком длинный")
                with STATE_LOCK:
                    searcher = SEARCHER
                if not searcher:
                    raise RuntimeError("Индекс не готов: загрузите документы и выполните индексацию")
                sources = data.get("sources") or None
                if sources is not None and not isinstance(sources, list):
                    raise ValueError("Некорректный список источников")
                mode = data.get("mode", "AUTO")
                if not isinstance(mode, str):
                    raise ValueError("Некорректный режим запроса")
                from query_router import route_query
                route_query(question, mode)
                history = data.get("history") or []
                if (not isinstance(history, list) or len(history) > 100
                        or any(not isinstance(item, dict) for item in history)):
                    raise ValueError("Некорректная история диалога")
                if sources is not None and any(not isinstance(source, str) for source in sources):
                    raise ValueError("Некорректный список источников")
                if u.path.endswith("/stream"):
                    return self._stream_answer(data, searcher, question, history, sources, mode)
                result = ask(searcher, question, history, sources, mode.upper())
                result["index_snapshot"] = getattr(searcher, "_corpus_cache_id", "")
                return self._json(200, result)

            if u.path == "/api/quiz/export":
                data = self._read_json(1024 * 1024)
                with_answers = data.get("with_answers") is True
                content = build_quiz_docx(data.get("quiz"), with_answers)
                filename = "Тест_с_ответами.docx" if with_answers else "Тест_без_ответов.docx"
                return self._download(content, filename)

            if u.path == "/api/upload":
                data = self._read_json()
                name = str(data.get("name", ""))
                if not name or Path(name).name != name or "\x00" in name:
                    raise ValueError("Недопустимое имя файла")
                ext = Path(name).suffix.lower()
                if ext not in config.ALLOWED_EXTENSIONS:
                    raise ValueError(f"Формат {ext or '(без расширения)'} не поддерживается")
                try:
                    content = base64.b64decode(data.get("data", ""), validate=True)
                except (binascii.Error, ValueError, TypeError) as e:
                    raise ValueError("Не удалось декодировать файл") from e
                if not content or len(content) > config.UPLOAD_MAX_MB * 1024 * 1024:
                    raise ValueError(f"Файл пуст или больше {config.UPLOAD_MAX_MB} МБ")
                validate_uploaded_content(name, content)
                config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
                dest = config.DOCS_DIR / name
                if dest.exists():
                    return self._json(409, {"error": "Файл с таким именем уже существует"})
                temp = dest.with_name(dest.name + ".uploading")
                temp.write_bytes(content)
                os.replace(temp, dest)
                try:
                    result = _reload_index()
                except Exception as e:
                    LAST_ERROR = str(e)
                    raise
                return self._json(201, {"ok": True, "index": result})

            if u.path == "/api/reindex":
                self._read_json(8192)
                try:
                    result = _reload_index()
                except Exception as e:
                    LAST_ERROR = str(e)
                    raise
                return self._json(200, {"ok": True, "index": result})
            return self._json(404, {"error": "Маршрут не найден"})
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:
            return self._json(500, {"error": str(e)})

    def _stream_answer(self, data, searcher, question, history, sources, mode):
        request_id = data.get("request_id", "")
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", request_id):
            raise ValueError("Некорректный request_id")

        first_verified = [None]

        def emit(event):
            if event.get("type") == "block" and first_verified[0] is None:
                first_verified[0] = event.get("elapsed_ms")
            try:
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError) as error:
                control.cancelled.set()
                raise PipelineCancelled("Соединение закрыто") from error

        control = PipelineControl(emit, timeout=config.LLM_TIMEOUT + 60)
        with STATE_LOCK:
            if request_id in ACTIVE_REQUESTS or len(ACTIVE_REQUESTS) >= 16:
                raise ValueError("Запрос уже существует или достигнут лимит активных запросов")
            ACTIVE_REQUESTS[request_id] = control
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            result = ask(searcher, question, history, sources, mode.upper(), control=control)
            result["index_snapshot"] = getattr(searcher, "_corpus_cache_id", "")
            control.check()
            result["first_verified_block_ms"] = (first_verified[0] if first_verified[0] is not None else
                                                  round((time.monotonic() - control.started) * 1000, 3))
            emit({"type": "result", "result": result})
        except Exception as error:
            try:
                emit({"type": "cancelled" if isinstance(error, PipelineCancelled) else "error",
                      "error": str(error)})
            except PipelineCancelled:
                pass
        finally:
            with STATE_LOCK:
                ACTIVE_REQUESTS.pop(request_id, None)


def main():
    global SEARCHER, LAST_ERROR
    if config.CHUNKS_FILE.exists():
        try:
            SEARCHER = Searcher()
        except Exception as e:
            LAST_ERROR = str(e)
    srv = ThreadingHTTPServer((config.WEB_HOST, config.WEB_PORT), Handler)
    print(f"Открой в браузере: http://{config.WEB_HOST}:{config.WEB_PORT}  (остановить: Ctrl+C)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
