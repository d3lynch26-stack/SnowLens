document.querySelectorAll('a[href="#emailForm"]').forEach(link => {
  link.addEventListener('click', () => { document.getElementById('emailForm-email').focus({preventScroll:true}); });
});
// Source tracking: ?ref=reddit -> hidden "source" field (safe characters only, otherwise "direct").
const rawRef = new URLSearchParams(window.location.search).get('ref') || '';
const cleanRef = rawRef.replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 40);
const signupSource = /^[a-zA-Z0-9_-]{1,40}$/.test(cleanRef) ? cleanRef : 'direct';
document.querySelectorAll('input[name="source"]').forEach(input => { input.value = signupSource; });
document.querySelectorAll('form').forEach(form => {
  const button = form.querySelector('button');
  const label = button.querySelector('.btn-label');
  const status = document.getElementById(form.id + '-status');
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (button.disabled || !form.reportValidity()) return;
    if (form.elements._gotcha.value) return;
    button.disabled = true; label.textContent = 'Sending…'; status.textContent = '';
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    try {
      const response = await fetch(form.action, {method:'POST', headers:{Accept:'application/json','Content-Type':'application/json'},
        body:JSON.stringify({email:form.elements.email.value, _gotcha:'', consent:'SnowLens pilot email updates; age 18+; policy 2026-12-26',
          source:form.elements.source ? form.elements.source.value : signupSource,
          skill_level:form.elements.skill_level ? form.elements.skill_level.value : ''}),signal:controller.signal});
      if (!response.ok) throw new Error('Submission was not accepted');
      status.textContent = 'Thank you. Your request was received. We will email you with pilot invites and updates.';
      form.reset();
      if (form.elements.source) form.elements.source.value = signupSource;
      label.textContent = 'Requested';
    } catch (error) {
      status.textContent = error.name === 'AbortError' ? 'We could not confirm receipt in time. Please try again or email hello@getsnowlens.com.' : 'We could not confirm your signup. Please try again or email hello@getsnowlens.com.';
      label.textContent = 'Try again'; button.disabled = false;
    } finally { clearTimeout(timeout); }
  });
});
