import * as Menu from "@radix-ui/react-dropdown-menu";
import { ChevronDown } from "lucide-react";
import { base, resources, type Tool } from "@/lib/site";

export default function ResourceMenu({
  tools,
  active,
}: {
  tools: Tool[];
  active: boolean;
}) {
  return (
    <Menu.Root defaultOpen>
      <Menu.Trigger data-active={active}>
        More <ChevronDown size={14} />
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content className="popup" sideOffset={6}>
          {tools.map((key) => (
            <Menu.Item key={key} asChild>
              <a href={base + "/" + key + "/"}>{resources[key]}</a>
            </Menu.Item>
          ))}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  );
}
