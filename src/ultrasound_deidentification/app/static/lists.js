// The part of the front page about labels: whether files get any during the review, and the list to choose them from.
// A person makes that list here, one label at a time. The server checks and keeps it.
import { askJson, attempt, get, make } from "./common.js";

let lists = [], // { name, groups: [{ name, labels }], own, undo }
  chosen = "",
  saving = Promise.resolve(), // the last change, which is sent before the next one
  isNaming = false; // whether there is a field for the name of a new group

/** What was chosen, as the server wants it. */
export const labelling = () => ({
  labels: get("labelling").checked ? chosen : null,
  suggest: get("suggest").checked && !get("suggest").disabled,
});

/** Until the last label that was typed has arrived. */
export const listsSaved = () => saving;

/** Show what was chosen last. */
export function showLists(state) {
  get("labelling").checked = state.labelling;
  get("suggest").checked = state.suggest;
  get("suggest").dataset.can = state.can_suggest ? "yes" : "";
  get("labelling").onchange = () => show();
  get("add-group").onclick = () => {
    isNaming = true;
    show();
    get("in-list").querySelector(".name input").focus();
  };
  get("reset-list").onclick = () => send("change_list", { name: chosen, groups: null });
  get("import-list").onclick = () => get("list-file").click();
  get("list-file").onchange = () => attempt(load);
  take(state);
}

/** Without the text search, it is not known where text is. The network may be left out of an installation. */
export function showSuggesting() {
  const [isOff, isThere] = [!get("text").checked, Boolean(get("suggest").dataset.can)];
  get("suggest").disabled = isOff || !isThere;
  get("suggest-says").textContent = !isThere
    ? "Not available, because the file label_reader.onnx is missing or damaged. You can choose labels without it."
    : isOff
      ? "Needs the removal of text, which is not selected above."
      : "Optional. Text such as R1, inside or outside the scan area, is compared with this list. What matches is shown with the file, and approving the file accepts it.";
}

function take({ lists: all, list }) {
  [lists, chosen] = [all, list];
  show();
}

/** One change after the other, because each one sends the whole list. `focus`: the group in which typing goes on. */
function send(what, values, focus) {
  const before = saving;
  return (saving = attempt(async () => {
    await before;
    take(await askJson(what, { json: typeof values === "function" ? values() : values }));
    if (focus !== undefined) fieldOf(focus)?.focus();
  }));
}

const groups = () => lists.find(({ name }) => name === chosen).groups;
const fieldOf = group =>
  [...get("in-list").querySelectorAll("input[data-group]")].find(each => each.dataset.group === group);

/** Change the labels of one group. */
const changeGroup = (group, change, focus) =>
  send(
    "change_list",
    () => ({
      name: chosen,
      groups: groups().map(each => (each.name === group ? { name: group, labels: change(each.labels) } : each)),
    }),
    focus,
  );

/** A field that hands over what was typed, after Enter or when the person goes on to something else. */
function field(group, values, done) {
  const input = make("input", { type: "text", autocomplete: "off", spellcheck: false, ...values });
  input.dataset.group = group;
  const finish = goesOn => {
    const text = input.value.trim();
    input.value = "";
    if (text) done(text, goesOn);
  };
  input.onkeydown = event => {
    if (event.key !== "Enter") return;
    event.preventDefault(); // it would start the review
    finish(true);
  };
  input.onblur = () => finish(false);
  return input;
}

async function load() {
  const [file] = get("list-file").files;
  get("list-file").value = ""; // so that the same file can be chosen again after a correction
  if (!file) return;
  const bytes = await file.arrayBuffer();
  let text;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    text = new TextDecoder("windows-1252").decode(bytes); // as Excel writes it on Windows
  }
  await send("import_list", { name: file.name.replace(/\.[^.]*$/, ""), text });
}

function show() {
  get("which-labels").hidden = !get("labelling").checked;
  const picker = get("lists");
  picker.replaceChildren(
    ...[true, false].flatMap(isOwn => {
      const some = lists.filter(({ own }) => own === isOwn).map(({ name }) => make("option", { value: name }, name));
      return some.length ? [make("optgroup", { label: isOwn ? "Your lists" : "To begin with" }, ...some)] : [];
    }),
  );
  picker.value = chosen;
  picker.onchange = () => {
    [chosen, isNaming] = [picker.value, false];
    show();
  };
  get("in-list").replaceChildren(...groups().map(row), ...(isNaming ? [newRow()] : []));
  get("add-group").hidden = isNaming;
  const { undo } = lists.find(({ name }) => name === chosen);
  get("reset-list").hidden = !undo;
  get("reset-list").textContent = undo === "remove" ? "Remove this list" : "Reset this list";
  showSuggesting();
}

function row({ name, labels }, _, all) {
  return make(
    "div",
    { className: "group" },
    make("span", { className: "quiet" }, name),
    make(
      "div",
      { className: "chips" },
      ...labels.map(label =>
        make(
          "span",
          { className: "chip" },
          label,
          make(
            "button",
            {
              type: "button",
              title: `Remove ${label}`,
              ariaLabel: `Remove ${label}`,
              onclick: () => changeGroup(name, there => there.filter(each => each !== label)),
            },
            "×",
          ),
        ),
      ),
      field(
        name,
        { placeholder: labels.length ? "Add a label" : "Type a label, then Enter", ariaLabel: `New label in ${name}` },
        // Several at once, as copied from a message or a table
        (text, goesOn) =>
          changeGroup(
            name,
            there => [...there, ...text.split(/[\n\t,;]+/).filter(each => each.trim())],
            goesOn ? name : undefined,
          ),
      ),
      ...(labels.length || all.length === 1
        ? []
        : [
            make(
              "button",
              {
                type: "button",
                className: "link",
                onclick: () =>
                  send("change_list", () => ({ name: chosen, groups: groups().filter(each => each.name !== name) })),
              },
              "Remove group",
            ),
          ]),
    ),
  );
}

function newRow() {
  const input = field("", { placeholder: "Name, for example Zone", ariaLabel: "Name of the new group" }, text => {
    isNaming = false;
    send("change_list", () => ({ name: chosen, groups: [...groups(), { name: text, labels: [] }] }), text);
  });
  return make(
    "div",
    { className: "group name" },
    make("span", { className: "quiet" }, "New group"),
    make("div", { className: "chips" }, input),
  );
}
