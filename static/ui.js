(function () {
  'use strict';
  const section = document.createElement('section'); section.className = 'card';
  const heading = document.createElement('h3'); heading.textContent = 'Диалоги и коллекции'; section.append(heading);
  const privacy = document.createElement('p');privacy.textContent='История хранится в этом браузере. Для переноса используйте экспорт JSON.';section.append(privacy);
  const warning = document.createElement('p'); warning.setAttribute('role', 'status');
  let storage;
  try { storage = localStorage; } catch { storage = {getItem() { return null; }, setItem() { throw new Error('localStorage недоступен'); }}; }
  const store = new RagUIStore.HistoryStore(storage);
  const button = (text, action) => { const element = document.createElement('button'); element.type = 'button'; element.textContent = text; element.onclick = action; return element; };
  const notify = () => { warning.textContent = store.error; };
  const busy = () => Boolean(activeStream);
  const applySources = () => {
    const sources = store.active()?.sources;
    if (Array.isArray(sources)) document.querySelectorAll('.doc input').forEach(input => {
      if (!input.disabled) input.checked = sources.includes(input.value);
    });
  };
  const theme = value => { document.documentElement.dataset.theme = value === 'dark' ? 'dark' : 'light'; };
  theme(store.state.theme);
  section.append(button('Светлая / тёмная', () => {
    store.state.theme = store.state.theme === 'dark' ? 'light' : 'dark'; theme(store.state.theme); store.persist(); notify();
  }), button('Новый диалог', () => {
    if (busy()) return;
    try { store.newDialog(crypto.randomUUID()); history.splice(0); chat.replaceChildren(); renderList(); notify(); }
    catch (error) { warning.textContent = error.message; }
  }));
  const search = document.createElement('input'); search.type = 'search'; search.placeholder = 'Поиск по истории';
  search.setAttribute('aria-label', 'Поиск по истории'); section.append(search);
  const list = document.createElement('div'); section.append(list);

  function restore(dialog) {
    if (busy()) return;
    store.state.active = dialog.id; store.persist(); chat.replaceChildren(); history.splice(0);
    for (const message of dialog.messages) {
      let rendered = fmt(message.content);
      try { if (message.role === 'assistant' && message.result?.structured) rendered = structuredHTML(message.result.structured); }
      catch { /* malformed stored structures are never inserted as HTML */ }
      const element = addMsg(message.role, rendered);
      if (Array.isArray(message.result?.hits)) {
        element._evidenceResult = message.result;
        const details = document.createElement('details'); details.className = 'sources';
        const summary = document.createElement('summary'); summary.textContent = 'Документальные основания'; details.append(summary);
        message.result.hits.forEach((hit, index) => {
          if (typeof hit?.meta?.source !== 'string') return;
          const row = document.createElement('div'); row.className = 'source';
          const link = document.createElement('a'); link.href = '/doc/' + encodeURIComponent(hit.meta.source);
          link.textContent = `[${index + 1}] ${hit.meta.source}`; row.append(link); details.append(row);
        }); element.append(details);
      }
      history.push({role: message.role, content: message.content});
    }
    applySources(); renderList(); notify();
  }
  function renderList() {
    list.replaceChildren();
    for (const dialog of store.search(search.value)) {
      const row = document.createElement('div');
      row.append(button(dialog.title, () => restore(dialog)), button('Удалить', () => {
        if (busy() || !confirm('Удалить этот сохранённый диалог?')) return;
        store.state.dialogs = store.state.dialogs.filter(d => d.id !== dialog.id);
        if (store.state.active === dialog.id) { store.state.active = null; history.splice(0); chat.replaceChildren(); }
        store.persist(); renderList(); notify();
      })); list.append(row);
    }
  }
  search.oninput = renderList;
  section.append(button('Экспорт истории JSON', () => {
    const link = document.createElement('a'); const url = URL.createObjectURL(new Blob([JSON.stringify(store.state, null, 2)], {type: 'application/json'}));
    link.href = url; link.download = 'rag-history.json'; link.click(); URL.revokeObjectURL(url);
  }));
  const collections = document.createElement('select'); collections.setAttribute('aria-label', 'Коллекция документов');
  function renderCollections() {
    collections.replaceChildren(); const placeholder = document.createElement('option'); placeholder.textContent = 'Коллекции'; placeholder.value = ''; collections.append(placeholder);
    store.state.collections.forEach((value, index) => { const option = document.createElement('option'); option.value = String(index); option.textContent = String(value.name); collections.append(option); });
  }
  collections.onchange = () => {
    const collection = store.state.collections[Number(collections.value)];
    if (collections.value === '' || !collection || !Array.isArray(collection.sources)) return;
    document.querySelectorAll('.doc input').forEach(input => { if (!input.disabled) input.checked = collection.sources.includes(input.value); });
    if (store.active()) { store.active().sources = collection.sources; store.persist(); notify(); }
  };
  section.append(collections, button('Сохранить подборку', () => {
    const name = prompt('Название коллекции'); if (!name?.trim()) return;
    if (store.state.collections.length >= 100) { warning.textContent = 'Лимит 100 коллекций'; return; }
    store.state.collections.push({name: name.slice(0, 100), sources: selectedSources()}); store.persist(); renderCollections(); notify();
  }), button('Удалить подборку', () => {
    if (collections.value === '' || !confirm('Удалить выбранную коллекцию?')) return;
    store.state.collections.splice(Number(collections.value), 1);store.persist();renderCollections();notify();
  }), warning);
  document.querySelector('.side').append(section);
  document.addEventListener('rag:answer', event => {
    store.addTurn(event.detail.request.question, event.detail.result, event.detail.request.sources, crypto.randomUUID()); renderList(); notify();
  });
  new MutationObserver(applySources).observe(document.querySelector('#docs'), {childList: true});
  renderList(); renderCollections(); notify();
  if (store.active()) restore(store.active());

  window.renderEvidenceExtras = function (content, data, chunkId, snapshot) {
    const parameters = 'id=' + encodeURIComponent(chunkId) + '&snapshot=' + encodeURIComponent(snapshot);
    const geometry = data.page_geometry;
    if (data.kind === 'pdf' && geometry && geometry.width > 0 && geometry.height > 0) {
      const container = document.createElement('div'); container.style.position = 'relative';
      const image = document.createElement('img'); image.alt = 'Оригинальная страница PDF'; image.style.width = '100%';
      image.src = '/api/evidence/page?' + parameters; container.append(image);
      image.onerror = () => { container.replaceChildren();const frame=document.createElement('iframe');frame.title='Оригинальная страница PDF';frame.src=data.original_url+'#page='+Number(data.page||1);container.append(frame); };
      const ns = 'http://www.w3.org/2000/svg', overlay = document.createElementNS(ns, 'svg');
      overlay.setAttribute('viewBox', `0 0 ${Number(geometry.width)} ${Number(geometry.height)}`);
      Object.assign(overlay.style, {position: 'absolute', inset: '0', width: '100%', height: '100%', pointerEvents: 'none'});
      let origins = false;
      for (const region of data.coordinates || []) {
        let shape;
        if (Array.isArray(region.bbox) && region.bbox.length === 4 && region.bbox.every(Number.isFinite)) {
          const [x0, y0, x1, y1] = region.bbox; shape = document.createElementNS(ns, 'rect');
          for (const [key, value] of Object.entries({x:x0,y:y0,width:Math.max(0,x1-x0),height:Math.max(0,y1-y0)})) shape.setAttribute(key, value);
        } else if (Array.isArray(region.origin) && region.origin.every(Number.isFinite)) {
          origins = true; shape = document.createElementNS(ns, 'circle'); shape.setAttribute('cx', region.origin[0]); shape.setAttribute('cy', region.origin[1]); shape.setAttribute('r', 5);
        }
        if (shape) { shape.setAttribute('fill', '#ffcc0055'); shape.setAttribute('stroke', '#b55b00'); overlay.append(shape); }
      }
      container.append(overlay); content.append(container);
      if (origins) { const note=document.createElement('p');note.textContent='Метки pypdf показывают только начала текстовых блоков, не точные границы цитаты.';content.append(note); }
    }
    for (const asset of data.assets || []) {
      const title=document.createElement('p');title.textContent=asset.caption|| (asset.kind==='table_region'?'Оригинальная область таблицы':'Оригинальный рисунок');
      const image=document.createElement('img');image.alt=title.textContent;image.src='/api/evidence/asset?'+parameters+'&asset='+encodeURIComponent(asset.id);content.append(title,image);
    }
  };
})();
