// Live RAG workspace controller for Velltrace (#workspace)
(() => {
  const docListEl = document.getElementById('rag-doc-list');
  const docCountEl = document.getElementById('rag-doc-count');
  const uploadBtnEl = document.getElementById('rag-upload-btn');
  const fileInputEl = document.getElementById('rag-file-input');
  const uploadStatusEl = document.getElementById('rag-upload-status');
  const dropZoneEl = document.getElementById('rag-drop-zone');
  const questionEl = document.getElementById('rag-question');
  const askBtnEl = document.getElementById('rag-ask-btn');
  const topKSelectEl = document.getElementById('rag-topk');
  const answerStatusEl = document.getElementById('rag-answer-status');
  const answerBodyEl = document.getElementById('rag-answer-body');
  const citationsEl = document.getElementById('rag-citations');
  const apiKeyRowEl = document.getElementById('rag-key-row');
  const apiKeyInputEl = document.getElementById('rag-api-key');

  if (!docListEl || !questionEl || !askBtnEl) return;

  const STORAGE_KEY = 'velltrace_api_key';
  if (apiKeyInputEl) {
    apiKeyInputEl.value = localStorage.getItem(STORAGE_KEY) || '';
    apiKeyInputEl.addEventListener('change', () => {
      localStorage.setItem(STORAGE_KEY, apiKeyInputEl.value.trim());
    });
  }

  function authHeaders(extra = {}) {
    const key = apiKeyInputEl ? apiKeyInputEl.value.trim() : '';
    return key ? { ...extra, 'X-API-Key': key } : extra;
  }

  function extLabel(name) {
    const idx = name.lastIndexOf('.');
    return idx === -1 ? 'DOC' : name.slice(idx + 1).toUpperCase();
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatAnswerWithMarkers(text) {
    return escapeHtml(text).replace(
      /\[(\d+)\]/g,
      '<span class="rag-marker" aria-label="Citation $1">$1</span>'
    );
  }

  function showAuthPrompt() {
    if (apiKeyRowEl) apiKeyRowEl.hidden = false;
  }

  function renderDocs(docs) {
    if (docCountEl) {
      docCountEl.textContent = docs.length === 1 ? '1 file' : `${docs.length} files`;
    }
    if (!docs.length) {
      docListEl.innerHTML =
        '<li class="ui-win__row rag-empty">No documents indexed yet. Add a PDF, Markdown or TXT file above.</li>';
      return;
    }

    docListEl.innerHTML = docs
      .map((doc, idx) => {
        const ext = extLabel(doc.source);
        const detail = doc.pages
          ? `${doc.pages} ${doc.pages === 1 ? 'page' : 'pages'} · ${doc.chunks} ${doc.chunks === 1 ? 'chunk' : 'chunks'}`
          : `${doc.chunks} ${doc.chunks === 1 ? 'chunk' : 'chunks'}`;
        const tone = (idx % 5) + 1;
        return `<li class="rag-doc-item">
          <span class="ui-avatar" data-tone="${tone}">${escapeHtml(ext.slice(0, 2))}</span>
          <span class="rag-doc-meta">
            <span class="rag-doc-name" title="${escapeHtml(doc.source)}">${escapeHtml(doc.source)}</span>
            <span class="rag-doc-sub">${escapeHtml(detail)}</span>
          </span>
          <span class="rag-doc-st">Indexed</span>
          <button class="rag-del-btn" type="button" data-del-source="${escapeHtml(doc.source)}" aria-label="Remove ${escapeHtml(doc.source)}">&times;</button>
        </li>`;
      })
      .join('');
  }

  async function refreshDocuments() {
    try {
      const res = await fetch('/documents', {
        headers: authHeaders(),
        credentials: 'same-origin',
      });
      if (res.status === 401) {
        showAuthPrompt();
        return;
      }
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.documents)) {
        renderDocs(data.documents);
      }
    } catch {
      // Static preview without FastAPI server keeps initial seeded rows.
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const form = new FormData();
    for (const file of files) {
      form.append('files', file);
    }

    uploadStatusEl.textContent =
      files.length === 1 ? `Indexing ${files[0].name}...` : `Indexing ${files.length} files...`;
    uploadStatusEl.dataset.state = 'busy';

    try {
      const res = await fetch('/ingest', {
        method: 'POST',
        headers: authHeaders(),
        body: form,
        credentials: 'same-origin',
      });
      if (res.status === 401) {
        showAuthPrompt();
        uploadStatusEl.textContent = 'Enter your X-API-Key to upload files.';
        uploadStatusEl.dataset.state = 'err';
        return;
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        uploadStatusEl.textContent = data.detail || `Upload failed (${res.status}).`;
        uploadStatusEl.dataset.state = 'err';
        return;
      }
      const count = data.total_chunks ?? 0;
      uploadStatusEl.textContent = `Indexed ${files.length} ${files.length === 1 ? 'file' : 'files'} (${count} ${count === 1 ? 'chunk' : 'chunks'}).`;
      uploadStatusEl.dataset.state = 'ok';
      await refreshDocuments();
    } catch {
      uploadStatusEl.textContent = 'Could not reach the API server.';
      uploadStatusEl.dataset.state = 'err';
    } finally {
      if (fileInputEl) fileInputEl.value = '';
    }
  }

  async function removeDocument(source) {
    uploadStatusEl.textContent = `Removing ${source}...`;
    uploadStatusEl.dataset.state = 'busy';
    try {
      const res = await fetch(`/documents/${encodeURIComponent(source)}`, {
        method: 'DELETE',
        headers: authHeaders(),
        credentials: 'same-origin',
      });
      if (res.status === 401) {
        showAuthPrompt();
        uploadStatusEl.textContent = 'Enter your X-API-Key to remove files.';
        uploadStatusEl.dataset.state = 'err';
        return;
      }
      if (!res.ok) {
        uploadStatusEl.textContent = `Could not remove ${source}.`;
        uploadStatusEl.dataset.state = 'err';
        return;
      }
      uploadStatusEl.textContent = `Removed ${source}.`;
      uploadStatusEl.dataset.state = 'ok';
      await refreshDocuments();
    } catch {
      uploadStatusEl.textContent = 'Could not reach the API server.';
      uploadStatusEl.dataset.state = 'err';
    }
  }

  async function runQuery() {
    const question = questionEl.value.trim();
    if (!question) {
      answerStatusEl.textContent = 'Type a question first';
      answerStatusEl.dataset.state = 'refused';
      questionEl.focus();
      return;
    }

    const topK = topKSelectEl ? Number(topKSelectEl.value) || 5 : 5;
    askBtnEl.disabled = true;
    answerStatusEl.textContent = 'Searching hybrid index and verifying quotes...';
    answerStatusEl.dataset.state = 'busy';

    try {
      const res = await fetch('/query', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ question, top_k: topK }),
        credentials: 'same-origin',
      });

      if (res.status === 401) {
        showAuthPrompt();
        answerStatusEl.textContent = 'API key required';
        answerStatusEl.dataset.state = 'refused';
        answerBodyEl.textContent = 'Enter your X-API-Key above and run the search again.';
        citationsEl.innerHTML = '';
        return;
      }

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        answerStatusEl.textContent = `Service error (${res.status})`;
        answerStatusEl.dataset.state = 'refused';
        answerBodyEl.textContent = data.detail || 'The upstream language model returned an error.';
        citationsEl.innerHTML = '';
        return;
      }

      if (data.verified) {
        const cCount = (data.citations || []).length;
        answerStatusEl.textContent = `Verified · ${cCount} ${cCount === 1 ? 'source quote' : 'source quotes'}`;
        answerStatusEl.dataset.state = 'verified';
      } else {
        answerStatusEl.textContent = 'Unverified · refused';
        answerStatusEl.dataset.state = 'refused';
      }

      answerBodyEl.innerHTML = formatAnswerWithMarkers(data.answer || '');

      const cites = Array.isArray(data.citations) ? data.citations : [];
      if (!cites.length) {
        citationsEl.innerHTML =
          '<p class="rag-no-cites">No verified passage matched above the relevance threshold.</p>';
      } else {
        citationsEl.innerHTML = cites
          .map((c) => {
            const loc = c.page != null ? `${c.source}, page ${c.page}` : c.source;
            return `<div class="rag-cite">
              <div class="rag-cite__head"><span class="rag-marker">${escapeHtml(c.id)}</span><span class="rag-cite__src">${escapeHtml(loc)}</span></div>
              <p class="rag-cite__quote">&ldquo;${escapeHtml(c.quote)}&rdquo;</p>
            </div>`;
          })
          .join('');
      }
    } catch {
      answerStatusEl.textContent = 'Connection error';
      answerStatusEl.dataset.state = 'refused';
      answerBodyEl.textContent = 'Could not reach the API server. Make sure the backend is running.';
      citationsEl.innerHTML = '';
    } finally {
      askBtnEl.disabled = false;
    }
  }

  if (uploadBtnEl && fileInputEl) {
    uploadBtnEl.addEventListener('click', () => fileInputEl.click());
  }
  if (fileInputEl) {
    fileInputEl.addEventListener('change', () => uploadFiles(fileInputEl.files));
  }

  if (dropZoneEl) {
    ['dragenter', 'dragover'].forEach((ev) => {
      dropZoneEl.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZoneEl.classList.add('is-drag');
      });
    });
    ['dragleave', 'drop'].forEach((ev) => {
      dropZoneEl.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZoneEl.classList.remove('is-drag');
      });
    });
    dropZoneEl.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files) {
        uploadFiles(e.dataTransfer.files);
      }
    });
  }

  docListEl.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-del-source]');
    if (btn) {
      removeDocument(btn.getAttribute('data-del-source'));
    }
  });

  askBtnEl.addEventListener('click', runQuery);
  questionEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      runQuery();
    }
  });

  // Load live documents only when served by FastAPI (avoids 404s in static previews).
  if (document.cookie.includes('velltrace_api=1')) {
    refreshDocuments();
  }
})();
