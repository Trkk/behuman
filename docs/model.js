// Match the training pipeline's lowercase word tokens, unigrams and bigrams.
function predict(text, model) {
  const stop = new Set(model.stop);
  const words = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(w => !stop.has(w));
  const counts = new Map();
  function count(term) {
    if (Object.hasOwn(model.terms, term)) counts.set(term, (counts.get(term) || 0) + 1);
  }
  words.forEach((word, i) => {
    count(word);
    if (i) count(words[i-1] + ' ' + word);
  });
  let sum = 0, squared = 0;
  for (const [term, n] of counts) {
    const [idf, weight] = model.terms[term];
    const tfidf = n * idf;
    sum += tfidf * weight;
    squared += tfidf ** 2;
  }
  if (!squared) return null;
  const logOdds = model.bias + sum / Math.sqrt(squared);
  return 1 / (1 + Math.exp(-logOdds));
}
if (typeof module !== 'undefined') module.exports = predict;
