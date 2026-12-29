// Many small images on one screen: a dialog as large as the window. At first, they are as large as they can be while
// all of them are visible at once, or of a size that is easy to look at if there are too many for that.
import { get, make } from "./common.js";

const SMALLEST = 56,
  LARGEST = 420,
  USUAL = 260; // pixels, width of an image
const FEWEST = 100, // the same at least, to have all of them on the screen: smaller ones show nothing
  SCROLLED = 180; // and if they do not all fit
const GAP = 6,
  HEADING = 52,
  SIDE = 24,
  ABOVE = 16,
  SHAPE = 3 / 4; // pixels, and height to width. As in grid.css

const contents = new WeakMap(); // image on the screen -> what puts its picture in
let nearby; // sees which images are on the screen, or soon will be

export const isOpen = () => Boolean(get("all-of-them")?.open);
export const close = () => get("all-of-them").close();

function build(closed) {
  const size = make("input", {
    id: "image-size",
    type: "range",
    min: SMALLEST,
    max: LARGEST,
    oninput: () => resize(Number(size.value)),
  });
  size.setAttribute("aria-label", "Image size");
  const box = make(
    "dialog",
    {
      id: "all-of-them",
      onclose: () => {
        nearby.disconnect();
        get("images-there").replaceChildren();
        closed();
      },
    },
    make(
      "div",
      { className: "title" },
      make(
        "div",
        {},
        make("h2", { id: "grid-name" }),
        make("p", { id: "grid-count", className: "quiet", role: "status" }),
      ),
      make(
        "div",
        { className: "buttons" },
        make("label", { className: "check" }, "Size", size),
        make("button", { type: "button", onclick: close }, "Close"),
      ),
    ),
    make("div", { id: "images-there" }),
  );
  box.setAttribute("aria-labelledby", "grid-name");
  document.body.append(box);
  nearby = new IntersectionObserver(
    seen => {
      for (const { isIntersecting, target } of seen)
        if (isIntersecting) {
          nearby.unobserve(target);
          contents.get(target)();
        }
    },
    { root: get("images-there"), rootMargin: "100%" },
  );
}

function resize(size) {
  get("image-size").value = size;
  get("images-there").style.setProperty("--size", `${size}px`);
}

/** The largest size at which all images are on the screen at once, if there is one. */
function fitting(groups) {
  const box = get("images-there"),
    width = box.clientWidth - 2 * SIDE,
    height = box.clientHeight - SIDE;
  const needed = size => {
    const columns = Math.max(1, Math.floor((width + GAP) / (size + GAP))),
      row = (width + GAP) / columns - GAP; // a row is filled to its end
    return groups.reduce(
      (sum, { heading, tiles }) =>
        sum + (heading.length ? HEADING : ABOVE) + Math.ceil(tiles.length / columns) * (row * SHAPE + GAP),
      0,
    );
  };
  for (let size = USUAL; size >= FEWEST; size -= 4) if (needed(size) <= height) return size;
  return SCROLLED;
}

/**
 * Show the images. `groups`: [{ heading: what stands above them, tiles }], each tile made with `tileOf`. `closed`: what
 * to do when it is closed. It counts only for the first time on a page.
 */
export function showGrid({ name, about, groups, closed = () => {} }) {
  if (!get("all-of-them")) build(closed);
  get("grid-name").textContent = name;
  get("grid-count").textContent = about;
  get("all-of-them").showModal();
  resize(fitting(groups));
  get("images-there").replaceChildren(
    ...groups.map(({ heading, tiles }) =>
      make(
        "section",
        {},
        heading.length ? make("h3", {}, ...heading) : "",
        make("div", { className: "images" }, ...tiles),
      ),
    ),
  );
  get("images-there").scrollTop = 0;
  for (const { tiles } of groups) tiles.forEach(watch);
}

/** Put the picture into an image as soon as it is nearly on the screen. With 20,000 images, all of them at once would
 * take half a second. */
export const watch = tile => nearby.observe(tile);

/** One of the images. `address`: where its picture is. `mark()`: what stands on it. Both come with `watch`. */
export function tileOf(address, name, onclick, mark = () => []) {
  const tile = make("button", { type: "button", title: name, onclick });
  contents.set(tile, () => {
    const image = make("img", { loading: "lazy", alt: name, onerror: () => tile.classList.add("unreadable") });
    image.src = address;
    tile.append(image, ...mark());
  });
  return tile;
}
