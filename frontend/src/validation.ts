export const MAX_UPLOAD_MB = 10;
const TYPES = new Set(["image/jpeg", "image/png"]);

/** A quick check before upload. The API checks the real file content again. */
export function validateFile(file: Pick<File, "name" | "type" | "size">): string | null {
  const extensionOk = /\.(jpe?g|png)$/i.test(file.name);
  if (!extensionOk || (file.type !== "" && !TYPES.has(file.type))) {
    return "Choose a JPG or PNG image.";
  }
  if (file.size === 0) return "This file is empty.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    return `This file is larger than ${MAX_UPLOAD_MB} MB.`;
  }
  return null;
}
