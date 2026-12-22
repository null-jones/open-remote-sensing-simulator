import { yamlLanguage } from '@codemirror/lang-yaml';

/** Whether this YAML holds comments, which saving removes (documents are stored canonically). */
export function hasComments(text: string): boolean {
  let found = false;
  yamlLanguage.parser.parse(text).iterate({
    enter: (node) => {
      if (node.name === 'Comment') found = true;
      return !found;
    },
  });
  return found;
}
