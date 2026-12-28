// The labels of one file: a list to click, a field to type into, and what seems to be on the image. A person decides
// about each. What is suggested has a dashed border, and is not chosen before somebody has confirmed it.
import { count, get, make } from "./common.js";

/** Two spellings of one label, as the server compares them: r1, R 1 and R-1. */
const tidy = text => text.normalize("NFKC").toLowerCase().replace(/[\s._\-–/]+/g, "") || text.trim();

const SHOWN = 5; // matches below the field

export class LabelPanel {
  /**
   * choose({ group, label, on, also }): give the open file a label, or take it away. add(group, label): a new one for the
   * list. leave(): the keys belong to the picture again.
   */
  constructor({ choose, add, leave }) {
    Object.assign(this, { choose, add, leave, groups: [], file: null, into: "", at: 0 });
    this.field = get("label-typed");
    this.field.oninput = () => {
      this.at = 0;
      this.hint();
    };
    this.field.onblur = () => {
      // After the click that has taken the focus: it may be about one of the matches
      setTimeout(() => document.activeElement !== this.field && !get("label-hint").matches(":focus-within") && this.empty(), 150);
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

  /** Show the labels of a file: `labels`, `suggested` and `forgotten` as from the server. */
  show(n, file) {
    this.file = file;
    const { labels, suggested, forgotten } = file,
      address = place => `cut/${n}/${place}`;
    // The same pictures stay, or they would flicker with each label
    const now = suggested.map(({ label, place }) => `${address(place)} ${label}`).join();
    if (get("suggested").dataset.now !== now)
      get("suggested").replaceChildren(
        ...suggested.map(({ group, label, place }, at) =>
          make(
            "div",
            { className: "suggestion" },
            make("img", { src: address(place), alt: "Text on the image" }),
            make("span", {}, `${label}?`),
            make("button", { type: "button", onclick: () => this.choose({ group, label, on: true }) }, "Use"),
            at || !this.clear().length ? make("span") : make("kbd", {}, "Y"),
          ),
        ),
      );
    get("suggested").dataset.now = now;
    const isSuggested = (group, label) => suggested.some(each => each.group === group && each.label === label);
    get("label-groups").replaceChildren(
      ...this.groups.flatMap(({ name, labels: there, one }) => [
        make("h3", {}, name),
        make(
          "div",
          { className: "chips", role: "group", ariaLabel: name },
          ...there.map((label, at) => {
            const on = Boolean(labels[name]?.includes(label));
            const chip = make(
              "button",
              {
                type: "button",
                className: isSuggested(name, label) ? "suggested" : at === there.length - 1 ? "unclear" : "",
                title: one && !on && labels[name] ? "Click to replace. Ctrl and click for a second label" : "",
                onclick: event =>
                  this.choose({ group: name, label, on: !on, also: event.ctrlKey || event.metaKey || event.shiftKey }),
              },
              label,
            );
            chip.setAttribute("aria-pressed", on);
            return chip;
          }),
          make(
            "button",
            { type: "button", className: "plus", ariaLabel: `New label in ${name}`, title: `New label in ${name}`, onclick: () => this.type(name) },
            "+",
          ),
        ),
      ]),
    );
    get("forgotten").replaceChildren(
      ...(forgotten.length ? [make("p", {}, "This exam"), ...forgotten.map(text => make("p", {}, text))] : []),
    );
  }

  /** The suggestions that can be used together. Of two zones, a person has to choose. */
  clear() {
    const one = new Set(this.groups.filter(each => each.one).map(({ name }) => name)),
      { suggested } = this.file;
    return suggested.filter(({ group }) => !one.has(group) || suggested.filter(each => each.group === group).length === 1);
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
          const on = !this.file.labels[group]?.includes(label);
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
  const { files, without, used, forgotten } = labels;
  get("saving-labels").replaceChildren(
    make("p", {}, `Labels, saved in labels.csv: ${files} of ${count(approved, "approved file")} labelled${without ? `, ${without} without a label` : ""}.`),
    ...used.map(({ group, labels: each }) =>
      make("p", { className: "quiet" }, `${group}: ${each.map(([label, n]) => (n > 1 ? `${label} (${n})` : label)).join(", ")}`),
    ),
    ...forgotten.map(text => make("p", {}, text)),
  );
}
