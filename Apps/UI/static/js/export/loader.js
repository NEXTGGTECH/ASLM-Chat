// Copyright NEXTGGTECH. Elastic License 2.0.

// Export viewer loader.
// Load the inlined ES module graph from blob URLs so the exported page works from local files.
(function bootstrapExportViewer() {
  const TOKEN_PREFIX = 'aslm-export-module:';
  const bundle = window.__aslmExportModules && typeof window.__aslmExportModules === 'object'
    ? window.__aslmExportModules
    : null;

  // Show a readable failure message in the page when the viewer cannot start.
  function showLoadError(message) {
    const container = document.querySelector('.export-page') || document.body;
    const error = document.createElement('div');
    error.className = 'export-load-error';
    error.textContent = message;
    container.appendChild(error);
  }

  if (!bundle || typeof bundle.entry !== 'string' || !bundle.modules || typeof bundle.modules !== 'object') {
    showLoadError('The exported chat viewer data is missing or damaged.');
    return;
  }

  const sources = bundle.modules;
  const resolvedUrls = new Map();
  const pendingIds = new Set();

  // Create and cache the blob URL of one module after resolving its dependency references.
  function moduleUrl(moduleId) {
    if (resolvedUrls.has(moduleId)) {
      return resolvedUrls.get(moduleId);
    }
    if (!Object.prototype.hasOwnProperty.call(sources, moduleId)) {
      throw new Error(`Missing exported module: ${moduleId}`);
    }
    if (pendingIds.has(moduleId)) {
      throw new Error(`Circular exported module import: ${moduleId}`);
    }
    pendingIds.add(moduleId);
    try {
      const source = String(sources[moduleId] || '').replace(
        /aslm-export-module:[^"'\s]+/g,
        function replaceModuleToken(token) {
          return moduleUrl(token.slice(TOKEN_PREFIX.length));
        }
      );
      const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
      resolvedUrls.set(moduleId, url);
      return url;
    } finally {
      pendingIds.delete(moduleId);
    }
  }

  // Import the viewer entry module and report startup failures.
  try {
    import(moduleUrl(bundle.entry)).catch(function reportImportError(error) {
      showLoadError(`Failed to render the exported chat: ${error && error.message ? error.message : error}`);
    });
  } catch (error) {
    showLoadError(`Failed to render the exported chat: ${error && error.message ? error.message : error}`);
  }
})();
