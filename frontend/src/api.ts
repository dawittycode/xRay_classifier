export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function cookie(name: string): string | null {
  const prefix = `${encodeURIComponent(name)}=`;
  const item = document.cookie.split("; ").find((part) => part.startsWith(prefix));
  return item ? decodeURIComponent(item.slice(prefix.length)) : null;
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    const csrf = cookie("spine_csrf");
    if (csrf) headers.set("X-CSRF-Token", csrf);
  }
  const response = await fetch(path, { credentials: "include", ...init, headers });
  if (!response.ok) {
    let message = "Request could not be completed.";
    try {
      const body = await response.json() as { detail?: string | { message?: string; reasons?: string[] } };
      if (typeof body.detail === "string") message = body.detail;
      else if (body.detail?.message) message = [body.detail.message, ...(body.detail.reasons ?? [])].join(" — ");
    } catch {
      // The generic safe message is retained for non-JSON gateway errors.
    }
    throw new ApiError(response.status, message);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export async function uploadDicom(file: File): Promise<unknown> {
  const form = new FormData();
  form.append("file", file, file.name);
  return api("/api/v1/inference/file", { method: "POST", body: form });
}
