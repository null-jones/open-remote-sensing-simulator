/** When the server is heard from again, everything is asked for afresh. */
export function followConnection(
  connection: { subscribe: (listener: (reachable: boolean) => void) => () => void },
  client: { invalidateQueries: () => unknown },
  offline: (value: boolean) => void,
) {
  return connection.subscribe((reachable) => {
    offline(!reachable);
    if (reachable) void client.invalidateQueries();
  });
}
