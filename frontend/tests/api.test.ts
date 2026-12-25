import { afterEach, describe, expect, it, vi } from "vitest";
import { getHealth, predict } from "../src/api";
import { validateFile } from "../src/validation";

const image = new File(["x"], "xray.png", { type: "image/png" });
const reply = (body: unknown, status = 200) =>
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status })));

afterEach(() => vi.unstubAllGlobals());

describe("API client", () => {
  // Regression test: the original page made up a prediction when the API failed.
  it("reports an offline API instead of inventing a result", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(predict(image, "baseline")).rejects.toMatchObject({ code: "offline" });
  });

  it("passes on the server's error", async () => {
    reply({ error: { code: "model_missing", message: "Not installed." } }, 503);
    await expect(predict(image, "resnet")).rejects.toMatchObject({
      code: "model_missing",
      message: "Not installed.",
    });
  });

  it("treats an HTML reply as an offline API", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html></html>")));
    await expect(getHealth()).rejects.toMatchObject({ code: "offline" });
  });
});

describe("file check", () => {
  it.each([
    ["scan.jpg", "image/jpeg", 10, null],
    ["SCAN.PNG", "", 10, null],
    ["scan.gif", "image/gif", 10, "Choose a JPG or PNG image."],
    ["scan.png", "application/pdf", 10, "Choose a JPG or PNG image."],
    ["scan.png", "image/png", 0, "This file is empty."],
    ["scan.png", "image/png", 11 * 1024 * 1024, "This file is larger than 10 MB."],
  ])("%s (%s, %i bytes)", (name, type, size, expected) => {
    expect(validateFile({ name, type, size })).toBe(expected);
  });
});
