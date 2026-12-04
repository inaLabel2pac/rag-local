(function (root) {
  'use strict';
  class HistoryStore {
    constructor(storage, key = 'rag-ui-v1') {
      this.storage = storage; this.key = key; this.error = ''; this.blocked = false;
      this.state = {version: 1, theme: 'light', active: null, dialogs: [], collections: []};
      try {
        const raw = storage.getItem(key);
        if (raw) {
          const value = JSON.parse(raw);
          if (value.version !== 1 || !Array.isArray(value.dialogs) || !Array.isArray(value.collections) ||
              value.dialogs.length > 100 || value.collections.length > 100 ||
              value.dialogs.some(d => typeof d.id !== 'string' || typeof d.title !== 'string' || !Array.isArray(d.messages) ||
                d.messages.length > 200 || d.messages.some(m => !['user', 'assistant'].includes(m.role) || typeof m.content !== 'string')) ||
              value.collections.some(c => !c || typeof c.name !== 'string' || !Array.isArray(c.sources) || c.sources.some(s => typeof s !== 'string'))) {
            throw new Error('Неизвестный формат сохранённой истории; данные не перезаписываются');
          }
          this.state = value;
        }
      } catch (error) { this.error = error.message; this.blocked = true; }
    }
    persist() {
      if (this.blocked) return false;
      try { this.storage.setItem(this.key, JSON.stringify(this.state)); this.error = ''; return true; }
      catch (error) { this.error = 'История не сохранена: ' + error.message; return false; }
    }
    newDialog(id) {
      if (this.state.dialogs.length >= 100) throw new Error('Лимит 100 диалогов; экспортируйте историю и удалите ненужные явно');
      const dialog = {id, title: 'Новый диалог', sources: [], messages: []};
      this.state.dialogs.push(dialog); this.state.active = id; this.persist(); return dialog;
    }
    active() { return this.state.dialogs.find(d => d.id === this.state.active); }
    addTurn(question, result, sources, id) {
      const dialog = this.active() || this.newDialog(id);
      if (dialog.messages.length >= 200) { this.error = 'Достигнут лимит сохранения текущего диалога'; return false; }
      if (!dialog.messages.length) dialog.title = question.slice(0, 80);
      dialog.sources = sources || [];
      const safeResult = {structured: result.structured, quiz: result.quiz, hits: result.hits,
        index_snapshot: result.index_snapshot, verification: result.verification};
      dialog.messages.push({role: 'user', content: question},
        {role: 'assistant', content: String(result.answer || ''), result: safeResult});
      return this.persist();
    }
    search(query) {
      const q = query.toLocaleLowerCase();
      return this.state.dialogs.filter(d => (d.title + ' ' + d.messages.map(m => m.content).join(' ')).toLocaleLowerCase().includes(q));
    }
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {HistoryStore};
  else root.RagUIStore = {HistoryStore};
})(globalThis);
