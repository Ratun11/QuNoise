
(function(){
  const nav = document.getElementById('primary-nav');
  const ham = document.querySelector('.hamburger');
  if (ham && nav){
    ham.addEventListener('click', () => {
      const isOpen = nav.classList.toggle('open');
      ham.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    });
  }
})();
