// The header of the new file as a table, for a person who wants to check it before the file is saved.
import { askJson, attempt, get, make } from "./common.js";

const GROUPS = {
  kept: ["Kept", "Read these. Dates are shifted, and ages of 90 and over become 90."],
  replaced: ["Replaced", "New random values."],
  added: ["Added", "Not in the original."],
  removed: ["Removed", "Not in the new file."],
  format: ["Image format", "Size and coding of the image, and how it was de-identified."],
};

let asked = 0,
  open = -1, // the file whose header is on the screen, or -1
  rows = [],
  originals = null; // the values of the original file, once somebody wants to see them

export const isInspecting = () => open >= 0;

/** Back to the picture. */
export function closeInspection() {
  asked++;
  open = -1;
  [rows, originals] = [[], null];
  get("metadata").hidden = true;
  get("fields").replaceChildren(); // no value of the last file may stay
  get("inspect").textContent = "Inspect";
  get("inspect").setAttribute("aria-expanded", false);
}

/** Show the header that file n would get now. */
export async function inspect(n) {
  const mine = ++asked;
  const answer = await askJson(`metadata/${n}`);
  if (mine !== asked) return;
  [open, rows, originals] = [n, answer.rows, null];
  const number = what => rows.filter(row => row.what === what).length;
  get("metadata-says").textContent = rows.length
    ? `${number("removed")} removed, ${number("replaced")} replaced, ${number("kept")} kept, ${number("format")} about the image format.`
    : "The metadata of images and videos is never copied, so the new file has none.";
  get("show-originals").hidden = !rows.length;
  get("inspect").textContent = "Close";
  get("inspect").setAttribute("aria-expanded", true);
  draw();
  get("metadata").hidden = false;
  get("metadata").scrollTop = 0;
  get("metadata").focus();
}

function draw() {
  get("show-originals").textContent = originals ? "Hide original values" : "Show original values";
  const columns = originals ? 3 : 2,
    cell = (text, quiet) => make("td", { className: quiet ? "quiet" : "" }, text);
  get("fields").replaceChildren(
    ...(rows.length
      ? [
          make(
            "thead",
            {},
            make(
              "tr",
              {},
              ...["Field", ...(originals ? ["Original"] : []), "New file"].map(name =>
                make("th", { scope: "col" }, name),
              ),
            ),
          ),
        ]
      : []),
    ...Object.entries(GROUPS).flatMap(([what, [name, says]]) => {
      const mine = rows.filter(row => row.what === what);
      if (!mine.length) return [];
      return make(
        "tbody",
        {},
        make(
          "tr",
          {},
          make(
            "th",
            { colSpan: columns, scope: "colgroup" },
            make("b", {}, `${name} (${mine.length})`),
            make("span", { className: "quiet" }, says),
          ),
        ),
        ...mine.map(({ name: field, field: label, new: value }) =>
          make(
            "tr",
            {},
            cell(label),
            ...(originals ? [cell(originals[field] ?? "", true)] : []),
            what === "removed" ? cell("Removed", true) : cell(value),
          ),
        ),
      );
    }),
  );
}

get("show-originals").onclick = () =>
  attempt(async () => {
    const n = open,
      values = originals ? null : await askJson(`originals/${n}`);
    if (open !== n) return;
    originals = values;
    draw();
  });
