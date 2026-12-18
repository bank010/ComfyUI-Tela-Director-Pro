// Run with node --test tests/test_director_ui.js. No ComfyUI server is needed.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");

const ui = readFileSync(join(__dirname, "../js/director_pro_ui.js"), "utf8");
const { parseState, makeSlot, segmentImages, mediaName, pruneRemovedPins } = runInNewContext(
    ui.replace(/^import .*$/gm, "") + "\n({parseState, makeSlot, segmentImages, mediaName, pruneRemovedPins})",
    {
        app: { registerExtension() {} },
        api: { fetchApi: async () => ({ ok: false }) },
        document: {
            createElement: tag => ({
                tag, children: [], style: {}, classList: { add() {} },
                append(...items) { this.children.push(...items); },
                appendChild(item) { this.children.push(item); },
            }),
        },
    },
);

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

test("mixed records, single media, first/last frames and pins use the same path", () => {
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
    pruneRemovedPins(s.global, g);
    assert.equal(g.framePins.length, 1);
    for (const [kind, ref, file] of [
        ["image", g.firstFrame, "shots/a.png"], ["image", g.lastFrame, "z.png"],
        ["video", g.refVideos[0], "v.mp4"], ["audio", g.refAudios[0], "a.wav"],
    ]) {
        const slot = makeSlot("media", ref, kind, {});
        assert.equal(slot.children.find(el => el.className === "tp-slot-lbl").title, file);
    }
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
