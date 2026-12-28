// Runs before the page is drawn, so a saved theme never flashes.
try {
  const theme = JSON.parse(localStorage.getItem("veriscore.learn.v1"))?.settings?.theme;
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch {
  // Unreadable storage: follow the system theme.
}
