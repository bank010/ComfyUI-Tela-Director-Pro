// Run with node --test tests/test_director_ui.js. No ComfyUI server is needed.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");

const ui = readFileSync(join(__dirname, "../js/director_pro_ui.js"), "utf8");
const api = { fetchApi: async () => ({ ok: false }) };
let extension;
const { parseState, makeSlot, segmentImages, mediaName, removeRetiredControls, updateRuntimeLabel,
    segmentMode } = runInNewContext(
    ui.replace(/^import .*$/gm, "") + "\n({parseState, makeSlot, segmentImages, mediaName, removeRetiredControls, updateRuntimeLabel, segmentMode})",
    {
        app: { registerExtension(value) { extension = value; } },
        api,
        requestAnimationFrame() {},
        setTimeout() {},
        document: {
            getElementById() { return {}; },
            createElement: tag => ({
                tag, children: [], style: {}, classList: { add() {}, toggle() {} },
                set innerHTML(value) { this.children = []; },
                append(...items) { this.children.push(...items); },
                appendChild(item) { this.children.push(item); },
                prepend(item) { this.children.unshift(item); },
                querySelector(selector) { return byClass(this, selector.slice(1))[0]; },
            }),
        },
    },
);

function byClass(root, name) {
    return root.children.flatMap(child => {
        if (!child?.tag) return [];
        return child.className?.split(" ").includes(name) ? [child] : byClass(child, name);
    });
}

// Configure the widgets after creating the UI, as LiteGraph does when restoring a graph.
async function createDirector() {
    class Director {
        widgets = [
            { name: "task_type", type: "combo", value: "ref2v" },
            { name: "width", type: "number", value: 480 },
            { name: "timeline_data", type: "text", value: "" },
        ];
        addDOMWidget(name, type, element) { return { element }; }
        onConfigure({ widgets_values }) {
            widgets_values.forEach((value, i) => { this.widgets[i].value = value; });
        }
    }
    await extension.beforeRegisterNodeDef(Director, { name: "TelaProDirector" });
    const node = new Director();
    node.onNodeCreated();
    const panel = node._telaProDomWidget.element;
    const task = () => panel.querySelector(".tp-task-type");
    const choose = value => { const el = task(); el.value = value; el.onchange(); };
    const select = i => byClass(panel, "tp-seg-block")[i].onclick();
    const configure = (taskType, state) => {
        node.onConfigure({ widgets_values: [taskType, 640, JSON.stringify(state)] });
    };
    const saved = () => JSON.parse(node.widgets[2].value);
    return { node, panel, task, choose, select, configure, saved };
}

test("segment task labels and aliases resolve before the legacy fallback", () => {
    for (const [segment, expected] of [
        [{ taskType: "t2v — Text to Video" }, "t2v"],
        [{ task_type: "FL2V · First and Last" }, "i2v"],
        [{ type: "r2v - 参考生视频" }, "ref2v"],
        [{ taskKey: "文生视频" }, "t2v"],
        [{ taskType: "图生视频 I2V" }, "i2v"],
        [{ taskType: "首尾帧" }, "i2v"],
        [{ taskType: "参考生视频" }, "ref2v"],
    ]) {
        assert.equal(segmentMode(segment), expected);
        for (const mode of ["ref2v", "i2v", "t2v"]) {
            assert.equal(segmentMode(segment, mode), expected);
        }
    }
    for (const segment of [{ taskType: "inherit", type: "r2v" }, { type: "input" }, {}]) {
        assert.equal(segmentMode(segment), "ref2v");
        for (const mode of ["ref2v", "i2v", "t2v"]) {
            assert.equal(segmentMode(segment, mode), mode);
        }
    }
});

test("new groups use concrete modes and start with the selected group's mode", async () => {
    const { panel, task, choose, select, saved } = await createDirector();
    const add = () => panel.querySelector(".tp-toolbar-left").querySelector(".primary").onclick();
    assert.deepEqual(task().children.map(o => o.value).sort(), ["i2v", "ref2v", "t2v"]);
    assert.equal(task().value, "ref2v");
    assert.equal(saved().segments[0].taskType, "ref2v");
    choose("i2v");
    add();
    assert.equal(task().value, "i2v");
    choose("t2v");
    select(0);
    add();
    assert.equal(task().value, "i2v");
    assert.deepEqual(saved().segments.map(s => s.taskType), ["i2v", "t2v", "i2v"]);
    choose("ref2v");
    select(0);
    assert.equal(task().value, "i2v");
});

test("hidden task_type keeps its widget position and migrates old timelines on configure", async () => {
    const { node, task, select, configure, saved } = await createDirector();
    const legacy = node.widgets[0];
    assert.equal(legacy.name, "task_type");
    assert.equal(legacy.type, "combo");
    assert.equal(legacy.hidden, true);
    assert.equal(legacy.computeLayoutSize().maxHeight, 0);
    configure("i2v — 图生视频 / 首尾帧 (Image to Video)", { segments: [
        { firstFrame: "a.png" }, { taskType: "inherit", enabled: false }, { taskType: "t2v" },
    ] });
    assert.equal(node.widgets[1].value, 640);
    assert.equal(task().value, "i2v");
    assert.deepEqual(saved().segments.map(s => s.taskType), ["i2v", "i2v", "t2v"]);
    select(2);
    assert.equal(task().value, "t2v");
    configure("ref2v", saved());
    select(0);
    assert.equal(task().value, "i2v");
    assert.equal(saved().segments[0].firstFrame, "a.png");
    configure("t2v", { segments: [{ prompt: "Legacy text" }] });
    assert.equal(task().value, "t2v");
    assert.equal(saved().segments[0].taskType, "t2v");
});

test("API import accepts timeline_data before the legacy task_type and keeps later edits", async () => {
    const { node, task, choose, select, saved } = await createDirector();
    const [legacy, , timeline] = node.widgets;
    timeline.value = JSON.stringify({ segments: [{ firstFrame: "start.png" }, { taskType: "t2v" }] });
    timeline.callback(timeline.value);
    legacy.value = "i2v";
    await Promise.resolve();
    assert.equal(task().value, "i2v");
    assert.deepEqual(saved().segments.map(s => s.taskType), ["i2v", "t2v"]);
    timeline.callback(timeline.value);
    await Promise.resolve();
    choose("ref2v");
    select(1);
    assert.deepEqual(saved().segments.map(s => s.taskType), ["ref2v", "t2v"]);
    assert.equal(saved().segments[0].firstFrame, "start.png");
});

test("per-segment selectors survive changes of active group and workflow reload", async () => {
    const { panel, task, choose, select, configure, saved } = await createDirector();
    configure("ref2v", {
        global: { commonEnabled: true, refs: ["shared.png"], refVideos: ["clip.mp4"] },
        segments: [
            { prompt: "Intro", seconds: 1.6 },
            { prompt: "Close-up", firstFrame: "first.png", lastFrame: "last.png", continuity: false },
            { prompt: "End", refs: ["end.png"], refVideos: ["clip.mp4"], swapEnabled: true },
        ],
    });
    const slots = () => byClass(panel.querySelector(".tp-card"), "tp-slot").length;
    const captions = () => byClass(panel, "tp-seg-block-sub").map(el => el.textContent);
    assert.equal(task().value, "ref2v");
    choose("t2v");
    select(1);
    choose("i2v");
    assert.equal(slots(), 2);
    select(2);
    choose("ref2v");
    assert.equal(slots(), 9);
    assert.equal(task().value, "ref2v");
    assert.deepEqual(captions(), ["T2V · Intro", "I2V · FF · LF", "Ref2V · P2 V1 A0 · Swap"]);
    select(0);
    assert.equal(slots(), 0);
    assert.equal(byClass(panel.querySelector(".tp-common-box"), "tp-slot").length, 3);
    assert.match(panel.querySelector(".tp-badge").textContent, /混合模式/);
    select(1);
    choose("t2v");
    assert.equal(slots(), 0);
    choose("i2v");
    configure("t2v", saved());
    select(1);
    assert.equal(task().value, "i2v");
    assert.equal(slots(), 2);
    const state = saved();
    assert.deepEqual(state.segments.map(s => s.taskType), ["t2v", "i2v", "ref2v"]);
    assert.equal(state.segments[1].firstFrame, "first.png");
    assert.equal(state.segments[1].lastFrame, "last.png");
    assert.equal(state.segments[1].continuity, false);
    assert.deepEqual(state.segments[2].refs, ["end.png"]);
    assert.deepEqual(state.global.refs, ["shared.png"]);
});

test("runtime label tracks the installed Tela release independently of its ABI", async () => {
    const label = {};
    for (const [version, abi, expected] of [
        ["0.5.26", 5, "Tela v0.5.26"], ["v0.5.23", 5, "Tela v0.5.23"], ["unknown", 4, "Tela —"],
    ]) {
        api.fetchApi = async path => ({
            ok: path === "/tela_pro/runtime_version", json: async () => ({ version, abi_version: abi }),
        });
        await updateRuntimeLabel(label);
        assert.equal(label.textContent, expected);
        assert.equal(label.title, "Tela C ABI v" + abi);
    }
    api.fetchApi = async () => { throw new Error("offline"); };
    await updateRuntimeLabel(label);
    assert.equal(label.textContent, "Tela —");
    assert.equal(label.title, "");
});

test("version 5 image records display both groups and preserve metadata on reload", () => {
    const refs = [0, 1, 2].map(index => ({
        index, imageFile: "in/" + index + ".png", fileName: "original.png", type: "input", subfolder: "",
    }));
    const segments = ["first", "second"].map(prompt => ({ prompt, durationSec: 15.083, frameCount: 362, refs }));
    const raw = { version: 5, frameRate: 24, totalFrames: 724, segments };
    const state = parseState(JSON.stringify(raw));
    const saved = parseState(JSON.stringify(state));
    assert.equal(saved.totalFrames, 724);
    assert.equal(saved.segments.length, 2);
    for (const [i, group] of saved.segments.entries()) {
        assert.equal(group.prompt, segments[i].prompt);
        assert.equal(group.seconds, 15.083);
        assert.deepEqual(JSON.parse(JSON.stringify(group.refs)), refs);
        assert.deepEqual([...segmentImages(saved.global, group)], refs.map(r => r.imageFile));
        for (const [index, ref] of group.refs.entries()) {
            const slot = makeSlot("picture", ref, "image", {});
            assert.equal(slot.children[0].src, "/tela_pro/thumb?file=in%2F" + index + ".png");
            assert.equal(slot.children[1].textContent, index + ".png");
        }
    }
});

test("mixed records, single media, and first/last frames use the same path", () => {
    const input = { filename: "a.png", subfolder: "shots", type: "input" };
    const s = parseState(JSON.stringify({
        global: { commonEnabled: true, refs: input },
        segments: [{
            refs: ["shots/a.png", { imageFile: "b.png" }], firstFrame: input, lastFrame: { fileName: "z.png" },
            refVideos: { videoFile: "v.mp4" }, refAudios: { audioFile: "a.wav" },
            framePins: [{ image: input, frame: 0 }, { image: "missing.png", frame: 3 }],
        }],
    }));
    const g = s.segments[0];
    assert.deepEqual([...segmentImages(s.global, g)], ["shots/a.png", "b.png"]);
    assert.equal(removeRetiredControls(s), true);
    assert.equal(g.framePins, undefined);
    for (const [kind, ref, file] of [
        ["image", g.firstFrame, "shots/a.png"], ["image", g.lastFrame, "z.png"],
        ["video", g.refVideos[0], "v.mp4"], ["audio", g.refAudios[0], "a.wav"],
    ]) {
        const slot = makeSlot("media", ref, kind, {});
        assert.equal(slot.children.find(el => el.className === "tp-slot-lbl").title, file);
    }
});

test("retired timeline pins are removed on load without changing media or swap controls", () => {
    const segment = {
        refs: [{ imageFile: "boat.png", fileName: "original.png" }], prompt: "Drift", seconds: 1.6,
        framePins: [{ image: "boat.png", frame: 0 }], keyframeUntil: 0, pins: "0", refMods: [],
    };
    const timeline = parseState(JSON.stringify({
        segments: [segment, { ...segment, swapEnabled: true, keyframeUntil: 0.7 }],
        batchWorkspaces: { r2v: { segments: [segment] } },
    }));
    assert.equal(removeRetiredControls(timeline), true);
    assert.equal(removeRetiredControls(timeline), false);
    const saved = JSON.parse(JSON.stringify(timeline));
    for (const group of [saved.segments[0], saved.batchWorkspaces.r2v.segments[0]]) {
        assert.deepEqual(group, { refs: segment.refs, seconds: 1.6, prompt: "Drift" });
    }
    assert.equal(saved.segments[1].pins, "0");
    assert.equal(saved.segments[1].keyframeUntil, 0.7);
    assert.equal(saved.segments[1].framePins, undefined);
});

test("incomplete records render empty slots without converting objects into filenames", () => {
    for (const ref of [null, 5, {}, { imageFile: 3 }, { filename: "x", type: "temp" },
        { filename: "x", subfolder: ".." }, { fileName: "[object Object]" }]) {
        assert.equal(mediaName(ref), "");
        assert.equal(makeSlot("empty", ref, "image", {}).children[0].textContent, "empty");
    }
    assert.equal(mediaName({ imageFile: { filename: "x.png", subfolder: "a" } }), "a/x.png");
    assert.equal(mediaName({ filename: "a/x.png", subfolder: "a" }), "a/x.png");
    assert.equal(parseState('[{"refs":"one.png"}]').segments[0].refs[0], "one.png");
});
