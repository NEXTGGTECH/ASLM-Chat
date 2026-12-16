// Copyright NEXTGGTECH. Elastic License 2.0.

import { imageSources, rows, webUrl } from './widget-primitives.js';

const MAX_IMAGES = 12;

// Use absolute image paths as CSP source expressions without allowing extra directives or a host wildcard.
function imagePolicySource(address) {
  if (/^\/api\/uploads\/[a-f0-9]{32}\/content\/$/.test(address)) return location.origin + address;
  const url = new URL(address);
  const hostname = url.hostname.replace(/\.$/, '');
  if (!/\.[a-z][a-z0-9-]*$/i.test(hostname) || /\.(?:localhost|local)$/i.test(hostname)) return '';
  if (!/^\/[A-Za-z0-9._~!$&()*+,=:@%/-]+$/.test(url.pathname) || url.pathname.endsWith('/')) return '';
  return url.origin + url.pathname;
}

// Resolve declared search results and old inline image URLs before constructing the sandbox document.
export function prepareWidgetImages(custom) {
  const fragment = document.createElement('template');
  fragment.innerHTML = custom.html;
  const images = new Map(rows(custom.images, MAX_IMAGES).map(image => [image.id, image]));
  const sources = new Set();
  const photos = Array.from(fragment.content.querySelectorAll('img')).filter(photo => {
    const src = photo.getAttribute('src') || '';
    return photo.hasAttribute('data-aslm-image') || /^https?:\/\//i.test(src.trim());
  });

  // Leave inline data images and model CSS intact while limiting network-backed images to the declared assets.
  for (const [index, photo] of photos.entries()) {
    const image = images.get(photo.dataset.aslmImage);
    const candidates = image ? imageSources(image) : [webUrl(photo.getAttribute('src')), webUrl(photo.dataset.aslmThumbnail)];
    const available = [];
    for (const address of index < MAX_IMAGES ? candidates.filter(Boolean) : []) {
      const source = imagePolicySource(address);
      if (!source) continue;
      sources.add(source);
      available.push(address);
    }
    photo.removeAttribute('srcset');
    photo.removeAttribute('data-aslm-thumbnail');
    photo.referrerPolicy = 'no-referrer';
    if (available[0]) {
      photo.setAttribute('src', available[0]);
    } else {
      photo.removeAttribute('src');
      photo.dataset.aslmImageUnavailable = '';
    }
    if (available[1] && available[1] !== available[0]) photo.dataset.aslmThumbnail = available[1];
    if (image?.alt && !photo.hasAttribute('alt')) photo.alt = image.alt;
  }

  // Keep the search result's source attached to the optional link in the generated layout.
  for (const link of fragment.content.querySelectorAll('a[data-aslm-source]')) {
    const href = webUrl(images.get(link.dataset.aslmSource)?.page_url);
    if (href) link.href = href;
    else link.removeAttribute('href');
  }
  return { html: fragment.innerHTML, sources: [...sources] };
}

// Retry thumbnails and keep the description when neither source can display an image.
export function installWidgetImageFallback() {
  const captions = new WeakMap();

  // Keep the original element available to scripts that set a new source later.
  function showMissing(image) {
    image.dataset.aslmImageUnavailable = '';
    image.loading = 'eager';
    if (!image.alt.trim() || captions.has(image)) return;
    const caption = document.createElement('span');
    caption.className = 'aslm-image-fallback';
    caption.textContent = image.alt;
    image.after(caption);
    captions.set(image, caption);
  }

  document.addEventListener('error', event => {
    const image = event.target;
    if (!(image instanceof HTMLImageElement)) return;
    if (image.dataset.aslmThumbnail) {
      const thumbnail = image.dataset.aslmThumbnail;
      delete image.dataset.aslmThumbnail;
      image.src = thumbnail;
    } else {
      showMissing(image);
    }
  }, true);
  document.addEventListener('load', event => {
    const image = event.target;
    if (!(image instanceof HTMLImageElement) || !image.hasAttribute('data-aslm-image-unavailable')) return;
    delete image.dataset.aslmImageUnavailable;
    captions.get(image)?.remove();
    captions.delete(image);
  }, true);
  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('img[data-aslm-image-unavailable]').forEach(showMissing);
  }, { once: true });
}
