# Third-Party Components

ASLM-Chat is licensed under the [Elastic License 2.0](LICENSE.md). This document lists third-party software used by ASLM-Chat, its copyright holders and licenses. Full license texts and bundled notices are in [NOTICES.md](NOTICES.md).

## Conventions

- `*` marks a package declared directly in `Settings/venv_requirements.json`; unmarked packages are transitive.
- Venv codes: `S` = `server`; `B` = `mcp-browser-agent`; `W` = `mcp-web-search`; `D` = `mcp-sandbox`.
- `pywin32` is installed on Windows only (`mcp` conditional dependency).
- `cryptography` is pinned to `46.0.3` in `mcp-web-search` and resolves to `51.0.1` in the other venvs.
- `indexed-zstd` is declared as `1.6.1` for macOS; `fpgen` pulls `1.7.2` transitively on platforms where that marker is not active.

## Python dependencies

| Package | Version | Copyright holder | License | Venv |
|---|---|---|---|---|
| [aiohappyeyeballs](https://pypi.org/project/aiohappyeyeballs/2.7.1/) | 2.7.1 | J. Nick Koston | PSF-2.0 | W |
| [aiohttp*](https://pypi.org/project/aiohttp/3.14.5/) | 3.14.5 | aio-libs contributors; Fedor Indutny (bundled llhttp) | Apache-2.0 AND MIT (bundled llhttp) | W |
| [aiosignal](https://pypi.org/project/aiosignal/1.4.0/) | 1.4.0 | Nikolay Kim, Andrew Svetlov, and aio-libs contributors | Apache-2.0 | W |
| [annotated-types](https://pypi.org/project/annotated-types/0.8.0/) | 0.8.0 | Adrian Garcia Badaracco, Samuel Colvin, Zac Hatfield-Dodds, and contributors | MIT | SBD |
| [ansicon](https://pypi.org/project/ansicon/1.89.0/) | 1.89.0 | Avram Lubkin | MPL-2.0 | B |
| [anyio](https://pypi.org/project/anyio/4.16.0/) | 4.16.0 | Alex Grönholm and contributors | MIT | SBWD |
| [argon2-cffi*](https://pypi.org/project/argon2-cffi/25.1.0/) | 25.1.0 | Hynek Schlawack and the argon2-cffi contributors | MIT | S |
| [argon2-cffi-bindings](https://pypi.org/project/argon2-cffi-bindings/26.2.0/) | 26.2.0 | Hynek Schlawack and the argon2-cffi-bindings contributors | MIT | S |
| [asgiref](https://pypi.org/project/asgiref/3.14.0/) | 3.14.0 | Django Software Foundation and individual contributors | BSD-3-Clause | S |
| [attrs](https://pypi.org/project/attrs/26.1.0/) | 26.1.0 | Hynek Schlawack and the attrs contributors | MIT | SBWD |
| [beautifulsoup4*](https://pypi.org/project/beautifulsoup4/4.15.0/) | 4.15.0 | Leonard Richardson | MIT | SW |
| [blessed](https://pypi.org/project/blessed/1.53.0/) | 1.53.0 | Jeff Quast, Erik Rose, and contributors | MIT | B |
| [brotli](https://pypi.org/project/brotli/1.2.1/) | 1.2.1 | The Brotli Authors | MIT | W |
| [camoucat*](https://pypi.org/project/camoucat/0.5.12/) | 0.5.12 | the Camoufox contributors (daijro) | MIT | B |
| [camoucore](https://pypi.org/project/camoucore/0.8.3/) | 0.8.3 | JWriter20 and the CamouCore contributors | MIT | B |
| [certifi](https://pypi.org/project/certifi/2026.11.20/) | 2026.11.20 | Kenneth Reitz and certifi contributors | MPL-2.0 | SBW |
| [cffi*](https://pypi.org/project/cffi/2.1.1/) | 2.1.1 | Armin Rigo, Maciej Fijalkowski, and contributors | MIT-0 | SBWD |
| [charset-normalizer](https://pypi.org/project/charset-normalizer/3.5.3/) | 3.5.3 | TAHRI Ahmed R. | MIT | SBW |
| [click](https://pypi.org/project/click/8.5.1/) | 8.5.1 | Pallets | BSD-3-Clause | SBWD |
| [cloakbrowser*](https://pypi.org/project/cloakbrowser/0.6.5/) | 0.6.5 | CloakHQ | MIT | W |
| [cloudpickle](https://pypi.org/project/cloudpickle/3.1.3/) | 3.1.3 | Cloudpickle contributors (Cloudpipe) | BSD-3-Clause | W |
| [cobble](https://pypi.org/project/cobble/0.1.4/) | 0.1.4 | Michael Williamson (includes inflection by Janne Vanhala) | BSD-2-Clause | S |
| [colorama](https://pypi.org/project/colorama/0.4.6/) | 0.4.6 | Jonathan Hartley | BSD-3-Clause | BW |
| [courlan](https://pypi.org/project/courlan/1.5.0/) | 1.5.0 | Adrien Barbaresi | Apache-2.0 | W |
| [cryptography*](https://pypi.org/project/cryptography/) | 46.0.3 (W) / 51.0.1 (B, D, S) | The Python Cryptographic Authority and individual contributors | Apache-2.0 OR BSD-3-Clause | SBWD |
| [curl-cffi*](https://pypi.org/project/curl-cffi/0.17.1/) | 0.17.1 | multippt, lexiforest, and curl_cffi developers | MIT | W |
| [cursory](https://pypi.org/project/cursory/2.1.0/) | 2.1.0 | Vinyzu | LGPL-3.0-or-later | B |
| [dateparser](https://pypi.org/project/dateparser/1.5.1/) | 1.5.1 | Scrapinghub (Zyte) and contributors | BSD-3-Clause | W |
| [defusedxml](https://pypi.org/project/defusedxml/0.7.1/) | 0.7.1 | Christian Heimes | PSF-2.0 | SW |
| [distro](https://pypi.org/project/distro/1.9.0/) | 1.9.0 | Nir Cohen | Apache-2.0 | S |
| [django*](https://pypi.org/project/django/6.1.4/) | 6.1.4 | Django Software Foundation and individual contributors | BSD-3-Clause | S |
| [django-cors-headers*](https://pypi.org/project/django-cors-headers/4.9.0/) | 4.9.0 | Otto Yiu and other contributors | MIT | S |
| [editor](https://pypi.org/project/editor/2.0.1/) | 2.0.1 | Tom Swirly (Tom Ritchford) | MIT | B |
| [et-xmlfile](https://pypi.org/project/et-xmlfile/2.0.0/) | 2.0.0 | openpyxl developers and contributors | MIT | S |
| [filelock*](https://pypi.org/project/filelock/4.7.0/) | 4.7.0 | Bernát Gábor and contributors | MIT | B |
| [flatbuffers](https://pypi.org/project/flatbuffers/26.12.11/) | 26.12.11 | Derek Bailey and FlatBuffers contributors | Apache-2.0 | S |
| [fpgen](https://pypi.org/project/fpgen/1.3.0/) | 1.3.0 | daijro | Apache-2.0 | B |
| [frozenlist](https://pypi.org/project/frozenlist/1.8.0/) | 1.8.0 | Nikolay Kim, Andrew Svetlov, and aio-libs contributors | Apache-2.0 | W |
| [google-auth](https://pypi.org/project/google-auth/2.63.7/) | 2.63.7 | Google Cloud Platform / Google LLC | Apache-2.0 | S |
| [google-genai*](https://pypi.org/project/google-genai/3.12.0/) | 3.12.0 | Google LLC | Apache-2.0 | S |
| [greenlet](https://pypi.org/project/greenlet/3.5.6/) | 3.5.6 | Armin Rigo, Christian Tismer, and contributors | MIT AND PSF-2.0 | BW |
| [h11](https://pypi.org/project/h11/0.16.0/) | 0.16.0 | Nathaniel J. Smith and other contributors | MIT | SBWD |
| [h2](https://pypi.org/project/h2/4.4.1/) | 4.4.1 | Cory Benfield and contributors | MIT | W |
| [hpack](https://pypi.org/project/hpack/4.2.0/) | 4.2.0 | Cory Benfield | MIT | W |
| [htmldate](https://pypi.org/project/htmldate/1.11.0/) | 1.11.0 | Adrien Barbaresi | Apache-2.0 | W |
| [httpcore](https://pypi.org/project/httpcore/1.0.9/) | 1.0.9 | Encode OSS Ltd | BSD-3-Clause | SBW |
| [httpcore2*](https://pypi.org/project/httpcore2/2.18.2/) | 2.18.2 | Pydantic Services Inc. and contributors; derived from httpcore by Encode OSS Ltd | BSD-3-Clause | SBD |
| [httpx*](https://pypi.org/project/httpx/0.29.0/) | 0.29.0 | Encode OSS Ltd | BSD-3-Clause | SBW |
| [httpx-ws](https://pypi.org/project/httpx-ws/0.10.0/) | 0.10.0 | François Voron | MIT | S |
| [httpx2*](https://pypi.org/project/httpx2/2.18.2/) | 2.18.2 | Pydantic Services Inc. and contributors | BSD-3-Clause | SBD |
| [hyperframe](https://pypi.org/project/hyperframe/6.2.1/) | 6.2.1 | Cory Benfield | MIT | W |
| [idna](https://pypi.org/project/idna/3.22/) | 3.22 | Kim Davies and contributors | BSD-3-Clause | SBWD |
| [indexed-zstd*](https://pypi.org/project/indexed-zstd/) | 1.6.1 (macOS direct) / 1.7.2 (transitive) | Marco Martinelli (with Maximilian Knespel) | MIT | B |
| [inquirer](https://pypi.org/project/inquirer/3.4.1/) | 3.4.1 | Miguel Ángel García | MIT | B |
| [jinxed](https://pypi.org/project/jinxed/2.1.1/) | 2.1.1 | Avram Lubkin (includes ncurses terminfo notices) | MPL-2.0 | B |
| [jiter](https://pypi.org/project/jiter/0.21.0/) | 0.21.0 | Samuel Colvin | MIT | S |
| [joblib](https://pypi.org/project/joblib/1.6.0/) | 1.6.0 | The joblib developers | BSD-3-Clause | W |
| [jsonschema](https://pypi.org/project/jsonschema/4.26.0/) | 4.26.0 | Julian Berman | MIT | SBD |
| [jsonschema-specifications](https://pypi.org/project/jsonschema-specifications/2025.9.1/) | 2025.9.1 | Julian Berman | MIT | SBD |
| [language-tags](https://pypi.org/project/language-tags/1.3.2/) | 1.3.2 | Onroerend Erfgoed (Flanders Heritage Agency) | MIT | B |
| [latex2mathml*](https://pypi.org/project/latex2mathml/3.81.1/) | 3.81.1 | Ronie Martinez | MIT | S |
| [lmstudio*](https://pypi.org/project/lmstudio/1.5.0/) | 1.5.0 | LM Studio | MIT | S |
| [lxml*](https://pypi.org/project/lxml/6.2.1/) | 6.2.1 | lxml dev team, Infrae, and contributors | BSD-3-Clause | SW |
| [magika](https://pypi.org/project/magika/1.0.3/) | 1.0.3 | Magika Developers | Apache-2.0 | S |
| [mammoth](https://pypi.org/project/mammoth/1.13.1/) | 1.13.1 | Michael Williamson | BSD-2-Clause | S |
| [markdown*](https://pypi.org/project/markdown/3.11.5/) | 3.11.5 | The Python Markdown Project (Manfred Stienstra, Yuri Takhteyev, and contributors) | BSD-3-Clause | S |
| [markdown-it-py](https://pypi.org/project/markdown-it-py/4.4.0/) | 4.4.0 | ExecutableBookProject; markdown-it contributors (Vitaly Puzrin, Alex Kocharin) | MIT | B |
| [markdownify](https://pypi.org/project/markdownify/1.2.4/) | 1.2.4 | Matthew Tretter | MIT | S |
| [markitdown*](https://pypi.org/project/markitdown/0.1.10/) | 0.1.10 | Microsoft Corporation | MIT | S |
| [mathml2omml*](https://pypi.org/project/mathml2omml/0.0.2/) | 0.0.2 | amedama | MIT | S |
| [mcp*](https://pypi.org/project/mcp/2.4.1/) | 2.4.1 | Anthropic, PBC; Model Context Protocol contributors | MIT | SBD |
| [mcp-types*](https://pypi.org/project/mcp-types/2.4.1/) | 2.4.1 | Anthropic, PBC; Model Context Protocol contributors | MIT | SBD |
| [mdurl](https://pypi.org/project/mdurl/0.1.2/) | 0.1.2 | Vitaly Puzrin, Alex Kocharin, and Taneli Hukkinen | MIT | B |
| [msgspec](https://pypi.org/project/msgspec/0.23.0/) | 0.23.0 | Jim Crist-Harif and msgspec contributors | BSD-3-Clause | S |
| [multidict](https://pypi.org/project/multidict/7.3.0/) | 7.3.0 | aio-libs contributors | Apache-2.0 | W |
| [myuri](https://pypi.org/project/myuri/5.1.1/) | 5.1.1 | Jake Writer and contributors | LGPL-3.0-or-later | B |
| [nh3*](https://pypi.org/project/nh3/0.3.8/) | 0.3.8 | Messense Lv | MIT | S |
| [nltk*](https://pypi.org/project/nltk/3.10.4/) | 3.10.4 | NLTK Project | Apache-2.0 | W |
| [numpy](https://pypi.org/project/numpy/2.5.5/) | 2.5.5 | NumPy Developers | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | SB |
| [ollama*](https://pypi.org/project/ollama/0.6.5/) | 0.6.5 | Ollama | MIT | S |
| [onnxruntime](https://pypi.org/project/onnxruntime/1.32.0/) | 1.32.0 | Microsoft Corporation | MIT | S |
| [openai*](https://pypi.org/project/openai/3.76.1/) | 3.76.1 | OpenAI; Karen Petrosyan (bundled httpx_aiohttp) | Apache-2.0 | S |
| [openpyxl](https://pypi.org/project/openpyxl/3.1.5/) | 3.1.5 | openpyxl developers | MIT | S |
| [opentelemetry-api*](https://pypi.org/project/opentelemetry-api/1.46.2/) | 1.46.2 | OpenTelemetry Authors | Apache-2.0 | SBD |
| [orjson*](https://pypi.org/project/orjson/3.13.0/) | 3.13.0 | ijl and orjson contributors | MPL-2.0 AND (Apache-2.0 OR MIT) | BW |
| [packaging](https://pypi.org/project/packaging/26.4/) | 26.4 | Donald Stufft and individual contributors | Apache-2.0 OR BSD-2-Clause | S |
| [pandas](https://pypi.org/project/pandas/3.1.2/) | 3.1.2 | The Pandas Development Team; AQR Capital Management, LLC; Lambda Foundry, Inc.; PyData Development Team | BSD-3-Clause | S |
| [pdfminer.six](https://pypi.org/project/pdfminer.six/20260107/) | 20260107 | Yusuke Shinyama, Pieter Marsman, and contributors | MIT | SW |
| [pdfplumber*](https://pypi.org/project/pdfplumber/0.11.11/) | 0.11.11 | Jeremy Singer-Vine | MIT | SW |
| [pillow*](https://pypi.org/project/pillow/13.0.0/) | 13.0.0 | Secret Labs AB, Fredrik Lundh, and Pillow contributors | MIT-CMU | SW |
| [platformdirs](https://pypi.org/project/platformdirs/4.16.0/) | 4.16.0 | The platformdirs developers | MIT | B |
| [playwright*](https://pypi.org/project/playwright/1.62.0/) | 1.62.0 | Microsoft Corporation | Apache-2.0 | BW |
| [primp*](https://pypi.org/project/primp/2.0.3/) | 2.0.3 | deedy5 | MIT | W |
| [propcache](https://pypi.org/project/propcache/0.5.4/) | 0.5.4 | Andrew Svetlov and aio-libs team | Apache-2.0 | W |
| [protobuf](https://pypi.org/project/protobuf/7.37.1/) | 7.37.1 | Google Inc. and protobuf contributors | BSD-3-Clause | S |
| [psutil*](https://pypi.org/project/psutil/7.2.2/) | 7.2.2 | Jay Loden, Dave Daeschler, Giampaolo Rodola | BSD-3-Clause | W |
| [pyasn1](https://pypi.org/project/pyasn1/0.6.5/) | 0.6.5 | Ilya Etingof and pyasn1 contributors | BSD-2-Clause | S |
| [pyasn1-modules](https://pypi.org/project/pyasn1-modules/0.4.2/) | 0.4.2 | Ilya Etingof and pyasn1 contributors | BSD-2-Clause | S |
| [pycparser](https://pypi.org/project/pycparser/3.12/) | 3.12 | Eli Bendersky | BSD-3-Clause | SBWD |
| [pydantic](https://pypi.org/project/pydantic/2.14.4/) | 2.14.4 | Pydantic Services Inc. and individual contributors | MIT | SBD |
| [pydantic-core](https://pypi.org/project/pydantic-core/2.50.5/) | 2.50.5 | Samuel Colvin and contributors | MIT | SBD |
| [pyee](https://pypi.org/project/pyee/13.0.1/) | 13.0.1 | Josh Holbrook | MIT | BW |
| [pygments](https://pypi.org/project/pygments/2.21.1/) | 2.21.1 | Pygments contributors (see AUTHORS) | BSD-2-Clause | B |
| [pyjwt](https://pypi.org/project/pyjwt/2.15.1/) | 2.15.1 | José Padilla | MIT | SBD |
| [pylatexenc*](https://pypi.org/project/pylatexenc/2.11/) | 2.11 | Philippe Faist | MIT | W |
| [pypdfium2*](https://pypi.org/project/pypdfium2/5.16.1/) | 5.16.1 | pypdfium2-team (geisserml) and PDFium/third-party authors | Apache-2.0 OR BSD-3-Clause; bundled PDFium and third-party licenses | SW |
| [pysocks](https://pypi.org/project/pysocks/1.7.1/) | 1.7.1 | Dan-Haim and PySocks contributors | BSD-3-Clause | B |
| [python-dateutil](https://pypi.org/project/python-dateutil/4.0.0/) | 4.0.0 | Paul Ganssle, Gustavo Niemeyer, and dateutil contributors | BSD-3-Clause | SW |
| [python-docx*](https://pypi.org/project/python-docx/1.2.0/) | 1.2.0 | Steve Canny | MIT | S |
| [python-multipart](https://pypi.org/project/python-multipart/0.0.37/) | 0.0.37 | Andrew Dunham and python-multipart contributors | Apache-2.0 | SBD |
| [python-pptx](https://pypi.org/project/python-pptx/1.0.2/) | 1.0.2 | Steve Canny | MIT | S |
| [pytz](https://pypi.org/project/pytz/2026.6/) | 2026.6 | Stuart Bishop | MIT | W |
| [pywin32](https://pypi.org/project/pywin32/312/) | 312 | Mark Hammond and contributors | Multiple bundled licenses (BSD-3-Clause-style, PSF-2.0, LGPL-2.1, MIT, Scintilla) | SBD |
| [pyyaml](https://pypi.org/project/pyyaml/6.0.5/) | 6.0.5 | Kirill Simonov, Ingy döt Net, and PyYAML contributors | MIT | B |
| [readchar](https://pypi.org/project/readchar/4.2.2/) | 4.2.2 | Miguel Ángel García | MIT | B |
| [referencing](https://pypi.org/project/referencing/0.37.0/) | 0.37.0 | Julian Berman | MIT | SBD |
| [regex](https://pypi.org/project/regex/2026.12.28/) | 2026.12.28 | Matthew Barnett (includes Secret Labs AB / CNRI Python portions) | Apache-2.0 AND CNRI-Python | W |
| [requests*](https://pypi.org/project/requests/2.34.2/) | 2.34.2 | Kenneth Reitz and Requests contributors | Apache-2.0 | SBW |
| [rich](https://pypi.org/project/rich/15.0.0/) | 15.0.0 | Will McGugan | MIT | B |
| [rich-click](https://pypi.org/project/rich-click/1.9.9/) | 1.9.9 | Phil Ewels | MIT | B |
| [rpds-py](https://pypi.org/project/rpds-py/2026.12.2/) | 2026.12.2 | Julian Berman | MIT | SBD |
| [runs](https://pypi.org/project/runs/1.3.0/) | 1.3.0 | Tom Ritchford | MIT | B |
| [screeninfo](https://pypi.org/project/screeninfo/0.9.0/) | 0.9.0 | Laura Kurczewska | MIT | B |
| [selectolax*](https://pypi.org/project/selectolax/0.4.13/) | 0.4.13 | Artem Golubin | MIT | W |
| [sniffio](https://pypi.org/project/sniffio/1.3.1/) | 1.3.1 | Nathaniel J. Smith and contributors | MIT OR Apache-2.0 | S |
| [socksio](https://pypi.org/project/socksio/1.0.0/) | 1.0.0 | Seth Michael Larson | MIT | W |
| [soupsieve](https://pypi.org/project/soupsieve/4.1.6/) | 4.1.6 | Isaac Muse | MIT | SW |
| [sqlparse](https://pypi.org/project/sqlparse/0.6.1/) | 0.6.1 | Andi Albrecht and contributors | BSD-3-Clause | S |
| [sse-starlette](https://pypi.org/project/sse-starlette/4.0.4/) | 4.0.4 | sysid | BSD-3-Clause | SBD |
| [starlette](https://pypi.org/project/starlette/1.11.2/) | 1.11.2 | Encode OSS Ltd | BSD-3-Clause | SBD |
| [tenacity](https://pypi.org/project/tenacity/9.1.4/) | 9.1.4 | Julien Danjou and contributors | Apache-2.0 | S |
| [tqdm](https://pypi.org/project/tqdm/4.70.2/) | 4.70.2 | tqdm developers | MPL-2.0 AND MIT | W |
| [trafilatura*](https://pypi.org/project/trafilatura/2.4.0/) | 2.4.0 | Adrien Barbaresi | Apache-2.0 | W |
| [truststore*](https://pypi.org/project/truststore/0.10.5/) | 0.10.5 | Seth Michael Larson and contributors | MIT | SBD |
| [typing-extensions](https://pypi.org/project/typing-extensions/4.16.0/) | 4.16.0 | Guido van Rossum, Jukka Lehtosalo, Łukasz Langa, Michael Lee, and contributors | PSF-2.0 | SBWD |
| [typing-inspection](https://pypi.org/project/typing-inspection/0.4.5/) | 0.4.5 | Pydantic Services Inc. | MIT | SBD |
| [tzdata](https://pypi.org/project/tzdata/2026.6/) | 2026.6 | Python Software Foundation and tzdata contributors | Apache-2.0 | SW |
| [tzlocal](https://pypi.org/project/tzlocal/5.4.5/) | 5.4.5 | Lennart Regebro | MIT | W |
| [ua-parser](https://pypi.org/project/ua-parser/1.0.2/) | 1.0.2 | ua-parser authors (Stephen Lamm, Lindsey Simon, and contributors) | Apache-2.0 | B |
| [ua-parser-builtins](https://pypi.org/project/ua-parser-builtins/202610/) | 202610 | ua-parser authors (derived from uap-core) | Apache-2.0 | B |
| [urllib3](https://pypi.org/project/urllib3/2.8.1/) | 2.8.1 | Andrey Petrov and contributors | MIT | SBW |
| [uvicorn](https://pypi.org/project/uvicorn/0.58.0/) | 0.58.0 | Encode OSS Ltd | BSD-3-Clause | SBD |
| [wcwidth](https://pypi.org/project/wcwidth/0.9.6/) | 0.9.6 | Jeff Quast | MIT | B |
| [websockets](https://pypi.org/project/websockets/17.4/) | 17.4 | Aymeric Augustin and contributors | BSD-3-Clause | S |
| [whitenoise*](https://pypi.org/project/whitenoise/6.12.0/) | 6.12.0 | David Evans | MIT | S |
| [wsproto](https://pypi.org/project/wsproto/1.3.2/) | 1.3.2 | Benno Rice and contributors | MIT | S |
| [xlsxwriter](https://pypi.org/project/xlsxwriter/3.3.7/) | 3.3.7 | John McNamara | BSD-2-Clause | S |
| [xmod](https://pypi.org/project/xmod/1.10.0/) | 1.10.0 | Tom Swirly | MIT | B |
| [yarl](https://pypi.org/project/yarl/1.25.1/) | 1.25.1 | Andrew Svetlov and aio-libs team | Apache-2.0 | W |
| [youtube-transcript-api*](https://pypi.org/project/youtube-transcript-api/1.2.6/) | 1.2.6 | Jonas Depoix | MIT | W |
| [yt-dlp*](https://pypi.org/project/yt-dlp/2026.12.12/) | 2026.12.12 | yt-dlp contributors | Unlicense | W |
| [zstandard](https://pypi.org/project/zstandard/0.26.0/) | 0.26.0 | Gregory Szorc | BSD-3-Clause | B |

### Development and test dependencies

These packages are used by tests and not installed in the runtime venvs. `packaging`, `Pygments` and `colorama` are also runtime dependencies listed above.

| Package | Version | Copyright holder | License |
|---|---|---|---|
| [iniconfig](https://pypi.org/project/iniconfig/2.3.1/) | 2.3.1 | Holger Krekel and others | MIT |
| [pluggy](https://pypi.org/project/pluggy/1.7.0/) | 1.7.0 | Holger Krekel and contributors | MIT |
| [pytest](https://pypi.org/project/pytest/9.2.0/) | 9.2.0 | Holger Krekel and pytest contributors | MIT |
| [pytest-django](https://pypi.org/project/pytest-django/4.14.0/) | 4.14.0 | Ben Firshman, Andreas Pelme, Ran Benita, and pytest-django contributors | BSD-3-Clause |

## Vendored frontend assets

These files are stored under `Apps/UI/static/` and are also used by the Deep Research export code in `Tools/deep_research/export.py`.

| Component | Version | Copyright holder | License | Files |
|---|---|---|---|---|
| [jQuery](https://jquery.com/) | 3.7.1 | OpenJS Foundation and other contributors | MIT | [jquery.min.js](Apps/UI/static/js/jquery.min.js) |
| [marked](https://marked.js.org/) | 15.0.12 | MarkedJS and Christopher Jeffrey | MIT | [marked.min.js](Apps/UI/static/js/vendor/marked.min.js) |
| [DOMPurify](https://github.com/cure53/DOMPurify) | 3.0.8 | Dr.-Ing. Mario Heiderich, Cure53 | MPL-2.0 OR Apache-2.0 | [purify.min.js](Apps/UI/static/js/vendor/purify.min.js) |
| [KaTeX](https://katex.org/) | 0.16.9 | Khan Academy and other contributors | MIT | [katex.min.js](Apps/UI/static/js/vendor/katex.min.js), [katex.min.css](Apps/UI/static/css/vendor/katex.min.css), [fonts](Apps/UI/static/css/vendor/fonts/) |
| [Mermaid](https://mermaid.js.org/) | 10.9.3 | Knut Sveidqvist | MIT | [mermaid.min.js](Apps/UI/static/js/vendor/mermaid.min.js) |
| [Highlight.js](https://highlightjs.org/) | 11.9.0 | Ivan Sagalaev and contributors | BSD-3-Clause | [highlight.min.js](Apps/UI/static/js/vendor/highlight.min.js), [atom-one-dark.min.css](Apps/UI/static/css/vendor/atom-one-dark.min.css) |
| [Inter (via @fontsource/inter)](https://github.com/rsms/inter) | 5.2.6 (font package); weights 300-700 | The Inter Project Authors; packaged by Google Inc. / Fontsource | OFL-1.1 | [webfont files](Apps/UI/static/css/fonts/inter/) |
| [Google Material Symbols / Material Icons](https://github.com/google/material-design-icons) | not versioned (31 SVG files) | Google LLC | Apache-2.0 | selected SVGs under [Apps/UI/static/img/](Apps/UI/static/img/) |
| [Feather Icons](https://feathericons.com/) | 4.29.2 | Cole Bemis (2013-2023) | MIT | copy.svg, eye.svg, paperclip.svg, chat-bubble.svg and adapted icons under [Apps/UI/static/img/ui/](Apps/UI/static/img/ui/) |

Other SVG icons under `Apps/UI/static/img/` are original ASLM-Chat assets.

### Components bundled in Mermaid 10.9.3

`Apps/UI/static/js/vendor/mermaid.min.js` is the prebuilt Mermaid 10.9.3 bundle and includes the following components. Their license texts are in [NOTICES.md](NOTICES.md).

| Component | Version | Copyright holder | License |
|---|---|---|---|
| `@braintree/sanitize-url` | 6.0.4 | Braintree | MIT |
| `cytoscape` | 3.28.1 | The Cytoscape Consortium | MIT |
| `cytoscape-cose-bilkent` | 4.1.0 | The Cytoscape Consortium | MIT |
| `d3` | 7.8.5 | Mike Bostock (2010-2023) | ISC |
| `d3-sankey` | 0.12.3 | Mike Bostock (2015) | BSD-3-Clause |
| `dagre-d3-es` | 7.0.10 | Thibaut Lassalle | MIT |
| `dayjs` | 1.11.10 | iamkun | MIT |
| `dompurify` | 3.1.6 | Dr.-Ing. Mario Heiderich, Cure53 (2024) | MPL-2.0 OR Apache-2.0 |
| `elkjs` | 0.9.2 | Ulf Rüegg | EPL-2.0 |
| `katex` | 0.16.11 | Khan Academy and other contributors | MIT |
| `khroma` | 2.1.0 | Fabio Spampinato, Andrew Maney | MIT |
| `lodash-es` | 4.17.21 | OpenJS Foundation and other contributors | MIT |
| `mdast-util-from-markdown` | 1.3.1 | Titus Wormer | MIT |
| `non-layered-tidy-tree-layout` | 2.0.2 | Michael Wong | MIT |
| `stylis` | 4.3.1 | Sultan Tarimo | MIT |
| `ts-dedent` | 2.2.0 | Tamino Martinius | MIT |
| `uuid` | 9.0.1 | Robert Kieffer and other contributors | MIT |
| `web-worker` | 1.3.0 | developit (Jason Miller) and contributors | Apache-2.0 |

## Downloaded components and data

These components are downloaded into the user profile at first run or on demand and are not stored in this repository.

| Component | Copyright holder | License | Notes |
|---|---|---|---|
| Camoucat browser binary | Camoucat contributors (daijro) | MPL-2.0 (Firefox-based browser); wrapper package MIT | Downloaded at first run by `Settings/first_run.py` from daijro/camoucat releases. |
| CloakBrowser Chromium binary | CloakHQ | CloakBrowser Binary License v1.3 (proprietary); wrapper package MIT | Downloaded at first run by `cloakbrowser`; full license text in [NOTICES.md](NOTICES.md). |
| Playwright browser binaries (Chromium/Firefox) | Microsoft Corporation; Chromium Authors; Mozilla and contributors | Chromium BSD-3-Clause; Firefox MPL-2.0; Playwright driver Apache-2.0 | Matching playwright 1.62.0; installed only when neither Camoucat nor CloakBrowser is used; not downloaded in the default configuration. |
| NLTK data: punkt_tab | Jan Strunk, Tibor Kiss, and NLTK contributors | No license file in the archive or NLTK data index | Punkt tokenizer models downloaded at first run by `nltk_resources.py`. |
| NLTK data: stopwords | NLTK Project and the sources listed in its README (Snowball, PostgreSQL, and others) | No license file in the archive or NLTK data index | Multilingual stopword lists downloaded at first run by `nltk_resources.py`. |
| NLTK data: bcp47 | IETF Trust and Unicode, Inc. | IETF Trust BSD-style license; Unicode License Agreement | BCP-47 registry and CLDR subdivision data downloaded at first run by `nltk_resources.py`. |

## External services and applications

These services and applications are not distributed with ASLM-Chat; their own terms and licenses apply.

| Service / application | Role | License / terms |
|---|---|---|
| Ollama | Local model runtime (`ollama-service_path`); Python client `ollama` is listed above. | MIT |
| LM Studio | Local model server; Python SDK `lmstudio` is listed above. | Proprietary application; SDK MIT |
| OpenAI API and compatible APIs | External inference endpoints; SDK `openai` is listed above. | OpenAI API terms; SDK Apache-2.0 |
| Google Gemini API | External inference endpoint; SDK `google-genai` is listed above. | Google API terms; SDK Apache-2.0 |
| Docker Desktop / Docker Engine | Runtime for the optional sandbox tool. | Docker terms |
| Microsoft Edge / Google Chrome / Chromium | Optional system browser for Deep Research PDF and DOCX export, with CloakBrowser Chromium as fallback. | Browser-specific licenses |
| Microsoft Office MML2OMML.XSL | Optional stylesheet for LaTeX-to-OMML conversion in DOCX export. | Microsoft Office license |
| Tor / Tor Browser | Optional SOCKS5 proxy for onion resources; not bundled or launched by ASLM-Chat. | Tor Project licenses |
| Search engines and hosted APIs | Google, DuckDuckGo, Startpage, Qwant, Brave, Yandex, Bing Images, Openverse, Tavily, Firecrawl, Brave Search API, SerpApi, and scraped sites accessed over the network. | Provider terms; no third-party code bundled |
| Python runtime, pip, virtualenv | Host-provided Python runtime and pip; `virtualenv` is used only as an embeddable-Python fallback. | Python PSF-2.0; pip MIT; virtualenv MIT |

## License notes

- **LGPL-3.0-or-later:** `cursory` 2.1.0 and `myuri` 5.1.1 (transitive in `mcp-browser-agent` through `camoucat` and `camoucore`). License and notice texts are in [NOTICES.md](NOTICES.md).
- **MPL-2.0 components:** `certifi`, `ansicon`, `jinxed`, `orjson`, `tqdm`, and DOMPurify (including the copy bundled in Mermaid; dual-licensed under MPL-2.0 or Apache-2.0). License texts are in [NOTICES.md](NOTICES.md).
- **Bundled notices:** `aiohttp` bundles llhttp (MIT); `pypdfium2` bundles PDFium and third-party components; `pywin32` includes `adodbapi` under LGPL-2.1 and other components; `numpy`, `pandas`, `pillow`, `django`, `playwright`, `openai`, `primp`, `lxml`, `jinxed`, `orjson`, `cryptography`, `packaging`, `sniffio`, `greenlet`, `et-xmlfile`, and `regex` include additional license notices. Bundled license files are reproduced in [NOTICES.md](NOTICES.md).
- **Mermaid bundle:** `mermaid.min.js` includes third-party components, including `elkjs` 0.9.2 under EPL-2.0. The EPL-2.0 and other applicable license texts are in [NOTICES.md](NOTICES.md).
- **CloakBrowser binary:** the Python wrapper is MIT; the downloaded Chromium binary uses the CloakBrowser Binary License v1.3 (text in [NOTICES.md](NOTICES.md)).
- **NLTK data:** `bcp47` includes the IETF Trust and Unicode license files, reproduced in [NOTICES.md](NOTICES.md). The `punkt_tab` and `stopwords` archives include README files but no explicit license file in the NLTK data index.
