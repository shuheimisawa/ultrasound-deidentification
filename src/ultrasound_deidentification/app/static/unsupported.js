// Runs in every browser, after the scripts of the page: both wait until the page is read, and keep their order. Where
// those did not run, because the browser does not know their language, the buttons do nothing. Then this script shows
// the text that a browser without scripts shows. It is written in the language of 2009, so that it runs there.
if (!document.documentElement.getAttribute("data-scripts")) {
  var message = document.createElement("p");
  message.className = "no-scripts";
  message.textContent = document.querySelector("noscript").textContent;
  document.body.insertBefore(message, document.body.firstChild);
}
