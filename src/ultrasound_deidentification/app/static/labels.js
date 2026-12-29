// The labels of a file, or of several that are chosen: a list to click, and a field to type into. What seems to be typed
// on the image has a dashed border. The file gets it once a person has approved the file, unless they take it away.
import { count, get, make } from "./common.js";

/** Two spellings of one label, as the server compares them: r1, R 1 and R-1. */
const tidy = text =>
  text
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[\s._\-–/]+/g, "") || text.trim();

const SHOWN = 5; // matches below the field

export class LabelPanel {
  /**
   * choose({ group, label, on, also }): give the files a label, or take it away. add(group, label): a new one for the
   * list; `sure`: a person has looked at the question of `ask`. leave(): the keys belong to the picture again.
   */
  constructor({ choose, add, leave }) {
    Object.assign(this, { choose, add, leave, groups: [], files: [], into: "", at: 0 });
    this.field = get("label-typed");
    this.field.oninput = () => {
      this.at = 0;
      this.hint();
    };
    this.field.onblur = () => {
      // After the click that has taken the focus: it may be about one of the matches
      setTimeout(
        () => document.activeElement !== this.field && !get("label-hint").matches(":focus-within") && this.empty(),
        150,
      );
    };
    this.field.onkeydown = event => {
      const buttons = [...get("label-hint").querySelectorAll("button")],
        by = { ArrowDown: 1, ArrowUp: -1 }[event.key];
      if (by && buttons.length) {
        this.at = Math.min(buttons.length - 1, Math.max(0, (this.at ?? -1) + by));
        this.mark();
      } else if (event.key === "Enter") buttons[this.at]?.click();
      else if (event.key === "Escape") this.done();
      else return;
      event.preventDefault();
      event.stopPropagation();
    };
  }

  /** `groups`: the list as the server gives it. */
  use(groups) {
    this.groups = groups ?? [];
    get("labels").hidden = !groups;
  }

  /**
   * Show the labels of these files, each as from the server with `labels`, and with `hinted`: the
   * suggested labels that an approval accepts. `keys`: of several files on the screen, the keys of these. `isHelping`:
   * a suggested label is on the screen, which is explained.
   */
  show(files, { keys = [], isHelping = false }) {
    if (!files.length) return; // they are on their way
    this.files = files;
    get("labels-for").replaceChildren(...keys.map(key => make("kbd", {}, String(key))));
    const isHinted = ({ hinted }, group, label) => hinted.some(each => each.group === group && each.label === label);
    get("label-groups").replaceChildren(
      ...this.groups.flatMap(({ name, labels: there, one }) => [
        make("h3", {}, name),
        make(
          "div",
          { className: "chips", role: "group", ariaLabel: name },
          ...there.map((label, at) => {
            const having = files.filter(({ labels }) => labels[name]?.includes(label)),
              suggested = files.filter(each => isHinted(each, name, label)),
              on = having.length + suggested.length === files.length; // then a click takes it away
            const chip = make(
              "button",
              {
                type: "button",
                className: suggested.length ? "suggested" : at === there.length - 1 ? "unclear" : "",
                title:
                  suggested.length && on
                    ? "Suggested from the image. Click to remove it"
                    : one && !on && files.some(({ labels }) => labels[name])
                      ? "Click to replace. Ctrl and click for a second label"
                      : "",
                onclick: event =>
                  this.choose({ group: name, label, on: !on, also: event.ctrlKey || event.metaKey || event.shiftKey }),
              },
              label,
            );
            chip.setAttribute("aria-pressed", having.length === files.length || (having.length ? "mixed" : false));
            return chip;
          }),
          make(
            "button",
            {
              type: "button",
              className: "plus",
              ariaLabel: `New label in ${name}`,
              title: `New label in ${name}`,
              onclick: () => this.type(name),
            },
            "+",
          ),
        ),
      ]),
    );
    get("hinted").hidden = !isHelping;
  }

  /** Whether a file has one label of this group as a rule, such as its zone. */
  takesOne(group) {
    return this.groups.some(({ name, one }) => name === group && one);
  }

  /** Type a label. `into`: the group of a new one. */
  type(into = "") {
    this.empty();
    this.into = into;
    this.field.placeholder = into ? `New label in ${into}` : "Type a label";
    this.field.focus();
  }

  /** The matches below the field. Enter takes the first, but never makes a new label out of a slip such as r12. */
  hint() {
    const typed = this.field.value.trim(),
      wanted = tidy(typed),
      box = get("label-hint");
    box.hidden = !typed;
    if (!typed) return;
    const all = this.groups.flatMap(({ name, labels }) => labels.map(label => ({ group: name, label })));
    const starts = all.filter(({ label }) => tidy(label).startsWith(wanted)),
      holds = all.filter(each => !starts.includes(each) && wanted.length > 1 && tidy(each.label).includes(wanted));
    const matches = [...starts, ...holds]
      .sort((one, other) => (tidy(other.label) === wanted) - (tidy(one.label) === wanted))
      .slice(0, SHOWN);
    const isNew = !all.some(({ label }) => tidy(label) === wanted);
    const entry = (label, says, onclick) =>
      make("button", { type: "button", tabIndex: -1, onclick }, label, make("span", {}, says));
    const groups = this.into ? [this.into] : this.groups.map(({ name }) => name);
    box.replaceChildren(
      ...(this.into ? [] : matches).map(({ group, label }) =>
        entry(label, group, () => {
          const on = !this.files.every(({ labels }) => labels[group]?.includes(label));
          this.done();
          if (on) this.choose({ group, label, on });
        }),
      ),
      ...(isNew || this.into
        ? [
            make("p", { className: "quiet" }, "Add to the list for all files:"),
            ...groups.map(group =>
              entry(typed, `New in ${group}`, () => {
                this.done();
                this.add(group, typed);
              }),
            ),
          ]
        : []),
    );
    if (!this.at) this.at = matches.length || this.into || !all.length ? 0 : null;
    this.mark();
  }

  /** The new label may be a name. Enter does not add it, because it was pressed for the label itself. */
  ask(group, label, question) {
    this.type(group);
    this.field.value = label;
    const add = () => {
      this.done();
      this.add(group, label, true);
    };
    get("label-hint").replaceChildren(
      make("p", {}, question),
      make("button", { type: "button", className: "sure", onclick: add }, `Add ${label}`),
    );
    get("label-hint").hidden = false;
    this.at = null;
  }

  mark() {
    [...get("label-hint").querySelectorAll("button")].forEach((button, at) =>
      button.setAttribute("aria-selected", at === this.at),
    );
  }

  empty() {
    [this.field.value, this.field.placeholder, this.into, this.at] = ["", "Type a label", "", 0];
    get("label-hint").hidden = true;
  }

  done() {
    this.empty();
    this.leave();
  }
}

/** What will be in the table, for the window before saving: every label, because people have typed some of them. */
export function showLabelsToSave(labels, approved) {
  get("saving-labels").hidden = !labels;
  if (!labels) return;
  const { files, used } = labels;
  get("saving-labels").replaceChildren(
    make("p", {}, `Labels, saved in labels.csv: ${files} of ${count(approved, "approved file")} labelled.`),
    ...used.map(({ group, labels: each }) =>
      make(
        "p",
        { className: "quiet" },
        `${group}: ${each.map(([label, n]) => (n > 1 ? `${label} (${n})` : label)).join(", ")}`,
      ),
    ),
  );
}
