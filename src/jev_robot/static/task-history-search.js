/* Shared instruction search for the two history views. */
(() => {
  'use strict';
  const normalize = value => typeof value === 'string' ? value.normalize('NFKC')
    .toLowerCase().replace(/[^\p{L}\p{M}\p{N}]+/gu, ' ').trim() : '';

  window.searchTaskHistory = (records, query, instruction) => {
    const phrase = normalize(query);
    if (!phrase) return {active: false, matches: records};

    const terms = [...new Set(phrase.split(' '))];
    const exact = [], phrases = [], keywords = [];
    for (const record of records) {
      const text = normalize(instruction(record));
      if (text === phrase) exact.push(record);
      else if (text.includes(phrase)) phrases.push(record);
      else if (terms.every(term => text.includes(term))) keywords.push(record);
    }
    return {active: true, matches: [...exact, ...phrases, ...keywords]};
  };
})();
