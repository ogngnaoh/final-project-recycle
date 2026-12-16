/* Synthetic browser boundaries only: no camera, network, photos, or ML. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");
const source = fs.readFileSync(process.env.CAPTURE_SCRIPT, "utf8");

function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}

function harness() {
    const elements = new Map();
    function element(id) {
        if (!elements.has(id)) {
            const listeners = new Map();
            elements.set(id, {
                checked: false, disabled: false, hidden: false, style: {},
                textContent: "", videoWidth: 1280, videoHeight: 720, readyState: 2,
                addEventListener(name, handler) { listeners.set(name, handler); },
                fire(name = "click") { return listeners.get(name)?.(); },
                removeAttribute(name) { delete this[name]; }
            });
        }
        return elements.get(id);
    }
    const video = element("camera");
    const canvas = element("canvas");
    const state = { mediaCalls: 0, fetches: [], encoded: [], drawn: [],
        revoked: [], urls: [], classifications: [], stopped: 0 };
    state.stream = { getTracks: () => [{ stop: () => { state.stopped += 1; } }] };
    state.media = async () => state.stream;
    state.play = async () => {};
    state.fetch = async () => ({ ok: true, json: async () => ({ category: "paper" }) });
    video.play = () => state.play();
    canvas.getContext = () => ({ drawImage: (...args) => state.drawn.push(args) });
    canvas.toBlob = (callback, type, quality) => state.encoded.push({ callback, type, quality });
    const window = {};
    vm.runInNewContext(source, {
        window, document: { getElementById: element },
        navigator: { mediaDevices: { getUserMedia: (constraints) => {
            state.mediaCalls += 1;
            state.constraints = constraints;
            return state.media();
        } } },
        URL: {
            createObjectURL(blob) { state.urls.push(blob); return `blob:${state.urls.length}`; },
            revokeObjectURL(url) { state.revoked.push(url); }
        },
        FormData: class {
            constructor() { this.entries = []; }
            append(...args) { this.entries.push(args); }
        },
        fetch: (...args) => { state.fetches.push(args); return state.fetch(...args); }
    });
    window.EcoSortCapture.install({
        video, canvas, startButton: element("start-camera"),
        scanButton: element("scan-button"), statusMessage: element("status"),
        onClassified: (result) => state.classifications.push(result)
    });
    const blob = { type: "image/jpeg", bytes: "same captured bytes" };
    return { ...window.EcoSortCapture, element, video, canvas, state, blob,
        start: () => element("start-camera").fire(),
        capture: () => element("scan-button").fire(),
        encode: (value = blob) => state.encoded.at(-1).callback(value),
        load: () => element("captured-image").onload(),
        confirm: () => element("confirm-capture").fire(),
        retake: () => element("retake-capture").fire()
    };
}

async function preview(h) {
    await h.start();
    h.capture();
    h.encode();
    h.load();
}

test("default is full frame; initialization never requests camera access", () => {
    const h = harness();
    assert.equal(h.state.mediaCalls, 0);
    assert.equal(h.element("square-framing").checked, false);
    assert.equal(h.element("scan-button").disabled, true);
    assert.equal(h.element("capture-guide").hidden, true);
    assert.deepEqual({ ...h.region(1280, 720, false) },
        { x: 0, y: 0, width: 1280, height: 720 });
});

for (const [width, height, x, y, side] of [
    [1280, 720, 352, 72, 576], [640, 480, 128, 48, 384],
    [480, 640, 48, 128, 384], [5, 3, 1, 0, 2], [1, 1, 0, 0, 1]
]) {
    test(`square guide and captured pixels agree for ${width}x${height}`, async () => {
        const h = harness();
        h.video.videoWidth = width;
        h.video.videoHeight = height;
        h.element("square-framing").checked = true;
        await h.start();
        const guide = h.element("capture-guide");
        assert.equal(guide.hidden, false);
        assert.equal(guide.style.left, `${100 * x / width}%`);
        assert.equal(guide.style.top, `${100 * y / height}%`);
        assert.equal(guide.style.width, `${100 * side / width}%`);
        assert.equal(guide.style.height, `${100 * side / height}%`);
        h.capture();
        assert.deepEqual(h.state.drawn[0].slice(1), [x, y, side, side, 0, 0, side, side]);
        assert.equal(h.canvas.width, side);
        assert.equal(h.canvas.height, side);
        assert.equal(h.state.fetches.length, 0);
    });
}

test("opening is locked against duplicate requests and a failed open is retryable", async () => {
    const h = harness();
    const open = deferred();
    h.state.media = () => open.promise;
    const first = h.start();
    await h.start();
    assert.equal(h.state.mediaCalls, 1);
    assert.equal(h.element("start-camera").disabled, true);
    open.reject(new Error("permission denied"));
    await first;
    assert.equal(h.element("start-camera").disabled, false);
    h.state.media = async () => h.state.stream;
    await h.start();
    assert.equal(h.state.mediaCalls, 2);
    assert.equal(h.element("scan-button").disabled, false);
});

test("play failure releases camera tracks and permits a fresh start", async () => {
    const h = harness();
    h.state.play = async () => { throw new Error("play failed"); };
    await h.start();
    assert.equal(h.state.stopped, 1);
    assert.equal(h.video.srcObject, null);
    assert.equal(h.element("start-camera").disabled, false);
});

for (const [width, height, ready] of [[0, 720, 2], [1280, 0, 2], [1.5, 1, 2], [1, 1, 1]]) {
    test(`unready dimensions/frame ${width}x${height}/${ready} do not encode or upload`, async () => {
        const h = harness();
        await h.start();
        h.video.videoWidth = width;
        h.video.videoHeight = height;
        h.video.readyState = ready;
        h.capture();
        assert.equal(h.state.drawn.length, 0);
        assert.equal(h.state.encoded.length, 0);
        assert.equal(h.state.fetches.length, 0);
        assert.equal(h.element("scan-button").disabled, false);
    });
}

test("capture creates exactly one JPEG at .92, waits for display, and never uploads early", async () => {
    const h = harness();
    await h.start();
    h.capture();
    h.capture();
    await h.confirm();
    assert.equal(h.state.encoded.length, 1);
    assert.deepEqual(h.state.drawn[0].slice(1), [0, 0, 1280, 720, 0, 0, 1280, 720]);
    assert.equal(h.state.encoded[0].type, "image/jpeg");
    assert.equal(h.state.encoded[0].quality, 0.92);
    assert.equal(h.element("square-framing").disabled, true);
    h.encode();
    assert.equal(h.element("capture-preview").hidden, false);
    assert.equal(h.element("confirm-capture").disabled, true);
    await h.confirm();
    assert.equal(h.state.fetches.length, 0);
    h.load();
    assert.equal(h.element("confirm-capture").disabled, false);
    assert.equal(h.element("retake-capture").disabled, false);
    assert.equal(h.state.fetches.length, 0);
});

test("retake discards the frozen image without upload or stale callback effects", async () => {
    const h = harness();
    await h.start();
    h.capture();
    h.encode();
    const staleLoad = h.element("captured-image").onload;
    h.load();
    h.retake();
    staleLoad();
    assert.deepEqual(h.state.revoked, ["blob:1"]);
    assert.equal(h.element("captured-image").src, undefined);
    assert.equal(h.element("capture-preview").hidden, true);
    assert.equal(h.element("scan-button").disabled, false);
    assert.equal(h.state.fetches.length, 0);
    await h.confirm();
    assert.equal(h.state.fetches.length, 0);
});

test("confirmation uploads the exact preview blob once and preserves /results contract", async () => {
    const h = harness();
    await preview(h);
    const reply = deferred();
    h.state.fetch = () => reply.promise;
    const first = h.confirm();
    await h.confirm();
    h.retake();
    h.capture();
    assert.equal(h.state.fetches.length, 1);
    assert.equal(h.element("confirm-capture").disabled, true);
    assert.equal(h.element("retake-capture").disabled, true);
    const [url, request] = h.state.fetches[0];
    assert.equal(url, "/results");
    assert.equal(request.method, "POST");
    assert.deepEqual(request.body.entries[0], ["image", h.blob, "capture.jpg"]);
    assert.equal(request.body.entries[0][1], h.state.urls[0]);
    reply.resolve({ ok: true, json: async () => ({ category: "glass" }) });
    await first;
    assert.deepEqual(h.state.classifications, [{ category: "glass" }]);
    assert.deepEqual(h.state.revoked, ["blob:1"]);
    assert.equal(h.element("capture-preview").hidden, true);
    await h.confirm();
    assert.equal(h.state.fetches.length, 1);
});

for (const failure of ["http", "network", "json"]) {
    test(`${failure} upload failure preserves the reviewed blob for explicit retry`, async () => {
        const h = harness();
        await preview(h);
        h.state.fetch = async () => {
            if (failure === "network") throw new Error("offline");
            return { ok: failure !== "http", json: async () => {
                if (failure === "json") throw new Error("bad JSON");
                return { error: { message: "Please retry" } };
            } };
        };
        await h.confirm();
        assert.equal(h.element("capture-preview").hidden, false);
        assert.equal(h.element("confirm-capture").disabled, false);
        assert.equal(h.element("retake-capture").disabled, false);
        assert.equal(h.state.revoked.length, 0);
        assert.equal(h.state.classifications.length, 0);
        h.state.fetch = async () => ({ ok: true, json: async () => ({ category: "paper" }) });
        await h.confirm();
        assert.equal(h.state.fetches.length, 2);
        assert.equal(h.state.fetches[1][1].body.entries[0][1], h.blob);
        assert.equal(h.state.encoded.length, 1);
    });
}

for (const failure of ["draw", "encode", "null", "png", "preview"]) {
    test(`${failure} capture failure is retryable without sending anything`, async () => {
        const h = harness();
        await h.start();
        if (failure === "draw") h.canvas.getContext = () => null;
        if (failure === "encode") h.canvas.toBlob = () => { throw new Error("encode failed"); };
        h.capture();
        if (failure === "null") h.encode(null);
        if (failure === "png") h.encode({ type: "image/png" });
        if (failure === "preview") {
            h.encode();
            h.element("captured-image").onerror();
            assert.deepEqual(h.state.revoked, ["blob:1"]);
        }
        assert.equal(h.element("scan-button").disabled, false);
        assert.equal(h.element("confirm-capture").disabled, true);
        assert.equal(h.state.fetches.length, 0);
    });
}
