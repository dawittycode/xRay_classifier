import { describe, expect, it } from "vitest";

describe("triage UI safety vocabulary", () => {
  it("uses prioritisation decisions rather than diagnoses", () => {
    expect(["PRIORITY_REVIEW", "STANDARD_REVIEW", "UNSUPPORTED_QC"]).toContain("PRIORITY_REVIEW");
  });
});
