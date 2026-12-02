/**
 * The welcome screen's discovery actions and the follow-up questions shown after an answer.
 *
 * Both are fixed, front-end text. The backend has no suggestions endpoint and its replies carry no
 * suggested questions, so these are chosen by simple, visible rules - no extra model call, no
 * hidden answer engine. Every one of them is sent through the normal chat API as an ordinary
 * question, so the answer is the assistant's grounded answer like any other.
 *
 * No company is named in this file: the company's name comes from `GET /v1/config` (`companyName`),
 * and every action has a neutral wording for a site that configures none.
 */

/**
 * @typedef {{ id: string, icon: string, title: string, description: string, question: string }} Discovery
 */

/**
 * The discovery actions as templates. `{company}` is the site's own name from `GET /v1/config`
 * (`companyName`); each entry also has a wording for when no name is configured, so nothing here
 * names one particular company.
 */
const DISCOVERY_TEMPLATES = Object.freeze([
  {
    id: 'services',
    icon: 'layers',
    title: 'Explore solutions and services',
    description: 'What is offered, and how it helps',
    question: ['What solutions and services does {company} offer?', 'What solutions and services do you offer?'],
  },
  {
    id: 'industries',
    icon: 'building',
    title: 'Discover industry expertise',
    description: 'The sectors served and the work done there',
    question: ['Which industries does {company} work with, and how does it help them?', 'Which industries do you work with, and how do you help them?'],
  },
  {
    id: 'case-studies',
    icon: 'award',
    title: 'Explore case studies',
    description: 'Client stories and the results delivered',
    question: ['Can you show me some {company} case studies?', 'Can you show me some case studies?'],
  },
  {
    id: 'insights',
    icon: 'book',
    title: 'Browse insights and resources',
    description: 'Blogs, white papers, webinars and news',
    question: ['What insights and resources does {company} publish, such as blogs, white papers and webinars?', 'What insights and resources do you publish, such as blogs, white papers and webinars?'],
  },
  {
    id: 'about',
    icon: 'info',
    title: ['Learn about {company}', 'Learn about us'],
    description: 'Who we are and what we do',
    question: ['Tell me about {company}: who you are and what you do.', 'Tell me about yourselves: who you are and what you do.'],
  },
  {
    id: 'expert',
    icon: 'people',
    title: 'Talk to an expert',
    description: 'Find the right way to reach the team',
    question: ['How can I talk to an expert at {company} about my project?', 'How can I talk to an expert about my project?'],
  },
]);

/**
 * The six discovery actions, worded for the configured company (or neutrally, without one).
 *
 * @param {string | undefined} [company]
 * @returns {readonly Discovery[]}
 */
export function discoveryFor(company) {
  return Object.freeze(
    DISCOVERY_TEMPLATES.map((template) =>
      Object.freeze({
        id: template.id,
        icon: template.icon,
        title: worded(template.title, company),
        description: template.description,
        question: worded(template.question, company),
      }),
    ),
  );
}

/** The neutral wording, used before the config has loaded (and by tests that need the shape). */
export const DISCOVERY = discoveryFor(undefined);

const MORE_DETAIL = 'Can you explain this in more detail?';
const RELATED_SOLUTIONS = 'What are the related solutions?';
const CASE_STUDIES = 'Show me relevant case studies.';
const INDUSTRIES = 'What industries does this apply to?';

const TOPICS = Object.freeze({
  caseStudies: /\bcase stud|client stor|success stor/iu,
  industries: /\bindustr|publish|healthcare|\beducation|edtech|e-learning/iu,
  solutions: /\bservice|solution|product|platform|offer/iu,
  contact: /\bcontact|expert|talk to|speak to|reach (?:you|your|the)|get in touch|demo\b/iu,
});

/**
 * Up to three follow-up questions for the latest answer.
 *
 * Rules, in order:
 * - An answer without sources (small talk, or nothing found) gets ways back into the site's content,
 *   not "explain this in more detail" about nothing.
 * - Otherwise the standard follow-ups, minus any that repeat the topic just asked about, minus any
 *   question already asked in this conversation.
 *
 * @param {{ question?: string, sources?: unknown[] }} answer
 * @param {string[]} asked every question asked so far, oldest first
 * @param {string | undefined} [company] the configured company name
 * @returns {string[]}
 */
export function followUpsFor(answer, asked = [], company = undefined) {
  const question = typeof answer?.question === 'string' ? answer.question : '';
  const previously = new Set(asked.map(normalise));
  const grounded = Array.isArray(answer?.sources) && answer.sources.length > 0;
  const discovery = discoveryFor(company);
  const expert = worded(['How can I talk to an expert at {company}?', 'How can I talk to an expert?'], company);

  const candidates = grounded
    ? [
        MORE_DETAIL,
        ...(TOPICS.solutions.test(question) ? [] : [RELATED_SOLUTIONS]),
        ...(TOPICS.caseStudies.test(question) ? [] : [CASE_STUDIES]),
        ...(TOPICS.industries.test(question) ? [] : [INDUSTRIES]),
        ...(TOPICS.contact.test(question) ? [] : [expert]),
      ]
    : [discovery[0].question, discovery[2].question, ...(TOPICS.contact.test(question) ? [] : [expert])];

  return candidates.filter((candidate) => !previously.has(normalise(candidate))).slice(0, 3);
}

/**
 * @param {string | readonly string[]} text a fixed string, or [with {company}, without a name]
 * @param {string | undefined} company
 */
function worded(text, company) {
  if (typeof text === 'string') return text;
  return company === undefined ? text[1] : text[0].replaceAll('{company}', company);
}

/** @param {string} text */
function normalise(text) {
  return String(text).toLowerCase().replace(/[^a-z0-9]+/gu, ' ').trim();
}
