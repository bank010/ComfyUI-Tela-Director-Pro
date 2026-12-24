// Run with node --test tests/test_director_ui.js. No ComfyUI server is needed.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");

const ui = readFileSync(join(__dirname, "../js/director_pro_ui.js"), "utf8");
const api = { fetchApi: async () => ({ ok: false }) };
const { parseState, makeSlot, segmentImages, mediaName, removeRetiredControls, updateRuntimeLabel,
    attachDirectorUI, segmentMode } = runInNewContext(
    ui.replace(/^import .*$/gm, "") + "\n({parseState, makeSlot, segmentImages, mediaName, removeRetiredControls, updateRuntimeLabel, attachDirectorUI, segmentMode})",
    {
        app: { registerExtension() {} },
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

test("segment task labels and aliases resolve before the global default", () => {
    for (const [segment, expected] of [
        [{ taskType: "t2v — Text to Video" }, "t2v"],
        [{ task_type: "FL2V · First and Last" }, "i2v"],
        [{ type: "r2v - 参考生视频" }, "ref2v"],
        [{ taskKey: "文生视频" }, "t2v"],
        [{ taskType: "图生视频 I2V" }, "i2v"],
        [{ taskType: "首尾帧" }, "i2v"],
        [{ taskType: "参考生视频" }, "ref2v"],
        [{ taskType: "inherit", type: "r2v" }, "inherit"],
        [{ type: "input" }, "inherit"],
        [{}, "inherit"],
    ]) {
        assert.equal(segmentMode(segment), expected);
        for (const mode of ["ref2v", "i2v", "t2v"]) {
            assert.equal(segmentMode(segment, mode), expected === "inherit" ? mode : expected);
        }
    }
});

test("per-segment selectors survive changes of global type, active group and workflow reload", () => {
    const global = { name: "task_type", value: "ref2v" };
    const timeline = { name: "timeline_data", value: JSON.stringify({
        global: { commonEnabled: true, refs: ["shared.png"], refVideos: ["clip.mp4"] },
        segments: [
            { prompt: "Intro", seconds: 1.6 },
            { prompt: "Close-up", firstFrame: "first.png", lastFrame: "last.png", continuity: false },
            { prompt: "End", refs: ["end.png"], refVideos: ["clip.mp4"], swapEnabled: true },
        ],
    }) };
    const node = {
        widgets: [global, timeline],
        addDOMWidget(name, type, element) { return { element }; },
    };
    attachDirectorUI(node);
    const panel = node._telaProDomWidget.element;
    const task = () => panel.querySelector(".tp-task-type");
    const slots = () => byClass(panel.querySelector(".tp-card"), "tp-slot").length;
    const select = i => byClass(panel, "tp-seg-block")[i].onclick();
    const choose = value => { const el = task(); el.value = value; el.onchange(); };
    const captions = () => byClass(panel, "tp-seg-block-sub").map(el => el.textContent);
    assert.equal(task().value, "inherit");
    select(1);
    choose("i2v");
    assert.equal(slots(), 2);
    select(2);
    choose("ref2v");
    assert.equal(slots(), 9);
    global.value = "t2v";
    global.callback();
    assert.equal(task().value, "ref2v");
    assert.deepEqual(captions(), ["T2V · Intro", "I2V · FF · LF", "Ref2V · P2 V1 A0 · Swap"]);
    select(0);
    assert.equal(slots(), 0);
    assert.equal(byClass(panel.querySelector(".tp-common-box"), "tp-slot").length, 3);
    assert.match(panel.querySelector(".tp-badge").textContent, /混合模式/);
    choose("t2v");
    select(1);
    choose("t2v");
    assert.equal(slots(), 0);
    choose("i2v");
    global.value = "ref2v";
    global.callback();
    node._telaProReload();
    assert.equal(task().value, "i2v");
    assert.equal(slots(), 2);
    const saved = JSON.parse(timeline.value);
    assert.deepEqual(saved.segments.map(s => s.taskType), ["t2v", "i2v", "ref2v"]);
    assert.equal(saved.segments[1].firstFrame, "first.png");
    assert.equal(saved.segments[1].lastFrame, "last.png");
    assert.equal(saved.segments[1].continuity, false);
    assert.deepEqual(saved.segments[2].refs, ["end.png"]);
    assert.deepEqual(saved.global.refs, ["shared.png"]);
    choose("inherit");
    assert.equal(slots(), 9);
    assert.equal(JSON.parse(timeline.value).segments[1].taskType, "inherit");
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
