// SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { test } from 'node:test';

const html = readFileSync(new URL('../assets/web/index.html', import.meta.url), 'utf8');
const source = readFileSync(new URL('../assets/web/app.js', import.meta.url), 'utf8');

function makeElement(value = '') {
    return { value, checked: false, disabled: false, textContent: '', options: [], add() {} };
}

test('Settings page exposes Server Port input, Save button, and feedback line', () => {
    assert.match(html, /id="server-port"[^>]*type="number"[^>]*min="1"[^>]*max="65535"/);
    assert.match(html, /id="server-port-save"/);
    assert.match(html, /id="server-port-feedback"/);
});

test('Server Port validates range, saves http_port, and rolls back on failure', async () => {
    const start = source.indexOf('async function applyRuntimeSettings(change) {');
    const end = source.indexOf('\nconst kvCacheLabel=', start);
    const saveStart = source.indexOf('async function saveServerPort(){');
    const saveEnd = source.indexOf('\nvoid runtimeSettings();', saveStart);
    assert.notEqual(start, -1);
    assert.notEqual(end, -1);
    assert.notEqual(saveStart, -1);
    assert.notEqual(saveEnd, -1);

    const elements = {
        'runtime-context': makeElement('auto'),
        'runtime-kv': makeElement('auto'),
        'length': makeElement('0'),
        'runtime-thinking': makeElement(),
        'runtime-idle-unload': makeElement('5'),
        'runtime-feedback': makeElement(),
        'server-port': makeElement('11434'),
        'server-port-save': makeElement(),
        'server-port-feedback': makeElement(),
    };
    let nextOk = true;
    let nextPort = 11434;
    let sent = null;
    const scope = {
        $: id => elements[id] || null,
        api: async (_path, options) => {
            sent = options.body ? JSON.parse(options.body) : null;
            if (!nextOk) return { ok: false };
            if (sent?.http_port !== undefined) nextPort = sent.http_port;
            return {
                ok: true,
                async json() {
                    return {
                        context: 'auto', kv: 'auto', output_limit: 0, thinking: false,
                        idle_unload_minutes: 5, http_port: nextPort, audio_duration_sec: 0,
                        audio_seed: 42, audio_options: '', sd_seed: 42, sd_width: 0,
                        sd_height: 0, sd_upscale: 0, web_search: false, web_search_timeout: 15,
                        search_scopes: 511, kokoro_voice: 'af_heart', chatterbox_voice: 'cemo',
                        chatterbox_language: 'en', chatterbox_languages: [], kokoro_voices: [],
                        chatterbox_voices: [],
                    };
                },
            };
        },
        applySearchScopeMask() {},
        populateWorkspaceVoicePicker() {},
        current: null,
        selectedModel: '',
        models: [],
        modelChooser: { value: '' },
        workspaceMode: { setOptions() {} },
        window: {},
        savedKvCache: 'auto',
        savedHttpPort: 11434,
        Number,
        runtimeSettings(change) { return scope.apply(change); },
    };
    runInNewContext(
        source.slice(start, end) +
            '\nthis.apply=applyRuntimeSettings;\n' +
            source.slice(saveStart, saveEnd) +
            '\nthis.save=saveServerPort;',
        scope,
    );

    for (const bad of ['', '0', '-5', '65536', '11434.5', 'abc']) {
        elements['server-port'].value = bad;
        sent = null;
        await scope.save();
        assert.equal(sent, null, `invalid port "${bad}" must not call the API`);
        assert.equal(elements['server-port-feedback'].textContent,
            'Enter a whole port number from 1 to 65535.');
    }

    elements['server-port'].value = '8080';
    await scope.save();
    assert.deepEqual(sent, { http_port: 8080 });
    assert.equal(scope.savedHttpPort, 8080);
    assert.equal(elements['server-port'].value, '8080');
    assert.equal(elements['server-port-feedback'].textContent,
        'Saved. Close and reopen ProsperoAI on your PS5 to apply the new port.');

    elements['server-port'].value = '9090';
    nextOk = false;
    await scope.save();
    assert.equal(elements['server-port'].value, '8080');
    assert.equal(elements['server-port-feedback'].textContent,
        'Could not save or load runtime settings.');
});
